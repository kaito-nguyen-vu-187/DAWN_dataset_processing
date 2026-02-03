"""
Complete AI Pipeline: Detection → Tracking → Pose → ReID
YOLOv11 Detect → YOLOv11 Track → YOLO Pose → OSNet ReID → Redis JSON

Author: AI Core Team
Version: 2.0
"""

import cv2
import json
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
import time

# Libraries
from ultralytics import YOLO
import torchreid


# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    """Pipeline configuration"""
    
    # Camera settings
    CAM_ID = "CAM_01"
    
    # Model paths
    YOLO_DETECT_MODEL = 'yolo11n.pt'  # YOLOv11 for detection
    YOLO_POSE_MODEL = 'yolo11n-pose.pt'  # YOLOv11 Pose
    REID_MODEL = 'osnet_x1_0'  # OSNet for ReID
    
    # Detection & Tracking parameters
    DETECTION_CONF_THRESHOLD = 0.45
    IOU_THRESHOLD = 0.5
    
    # ReID parameters
    REID_FEATURE_DIM = 512
    
    # Processing
    PROCESS_EVERY_N_FRAMES = 1
    
    # Output
    OUTPUT_DIR = './outputs/frames'  # Output directory for JSON files
    SAVE_ANNOTATED_VIDEO = True


# ============================================================================
# MODEL MANAGER
# ============================================================================
class ModelManager:
    """Manage all AI models"""
    
    def __init__(self):
        print("🔧 Initializing models...")
        
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"📱 Device: {self.device}")
        
        # 1. YOLOv11 for Detection with Tracking
        print(f"Loading YOLOv11 Detection+Tracking: {Config.YOLO_DETECT_MODEL}")
        self.yolo_tracker = YOLO(Config.YOLO_DETECT_MODEL)
        
        # 2. YOLOv11 Pose for keypoints
        print(f"Loading YOLOv11 Pose: {Config.YOLO_POSE_MODEL}")
        self.yolo_pose = YOLO(Config.YOLO_POSE_MODEL)
        
        # 3. OSNet for ReID
        print(f"Loading OSNet ReID: {Config.REID_MODEL}")
        self.reid_model = torchreid.models.build_model(
            name=Config.REID_MODEL,
            num_classes=1000,
            loss='softmax',
            pretrained=True
        )
        self.reid_model.eval()
        self.reid_model = self.reid_model.to(self.device)
        
        print("✅ All models loaded successfully!\n")
    
    def extract_reid_features(self, image: np.ndarray) -> List[float]:
        """
        Extract ReID feature vector from cropped person image
        
        Args:
            image: BGR image of person (cropped from bbox)
            
        Returns:
            Feature vector as list of floats (512-dim)
        """
        if image.size == 0:
            return [0.0] * Config.REID_FEATURE_DIM
        
        # Resize to 256x128 (standard for person ReID)
        img_resized = cv2.resize(image, (128, 256))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        
        # Normalize
        img_normalized = img_rgb.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_normalized - mean) / std
        
        # Convert to tensor [1, 3, 256, 128]
        img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).unsqueeze(0)
        img_tensor = img_tensor.to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.reid_model(img_tensor)
            features = features.cpu().numpy().flatten()
            
            # L2 normalize
            features = features / (np.linalg.norm(features) + 1e-12)
        
        return features.tolist()


# ============================================================================
# PIPELINE
# ============================================================================
class DetectionPipeline:
    """Main detection pipeline"""
    
    def __init__(self, model_manager: ModelManager):
        self.models = model_manager
        
    def extract_keypoints(self, keypoints_data, person_idx: int) -> List[Dict[str, Any]]:
        """
        Extract keypoints: nose, ears, shoulders
        
        COCO Keypoint indices:
        0: Nose
        3: Left Ear
        4: Right Ear
        5: Left Shoulder
        6: Right Shoulder
        
        Returns:
            List of keypoint dicts with name and xy coordinates
        """
        kpts = keypoints_data[person_idx].xy[0].cpu().numpy()
        confs = keypoints_data[person_idx].conf[0].cpu().numpy()
        
        keypoint_mapping = {
            'nose': 0,
            'l_ear': 3,
            'r_ear': 4,
            'l_shoulder': 5,
            'r_shoulder': 6
        }
        
        result = []
        for name, idx in keypoint_mapping.items():
            if confs[idx] > 0.3:  # Only include if confidence > 0.3
                result.append({
                    'name': name,
                    'xy': [float(kpts[idx][0]), float(kpts[idx][1])]
                })
        
        return result
    
    def process_frame(self, 
                     frame: np.ndarray, 
                     frame_id: int, 
                     fps: float) -> Dict[str, Any]:
        """
        Process single frame through complete pipeline
        
        Pipeline:
        1. YOLOv11 Detection + Tracking → bbox + track_id
        2. YOLO Pose → keypoints
        3. OSNet ReID → feature vector
        4. Package JSON
        
        Args:
            frame: Input frame (BGR)
            frame_id: Frame number
            fps: Video FPS
            
        Returns:
            JSON-ready dict with all detections
        """
        h, w = frame.shape[:2]
        
        # Calculate timestamp
        timestamp = frame_id / fps
        
        # Step 1: Detection + Tracking (YOLOv11)
        track_results = self.models.yolo_tracker.track(
            frame,
            persist=True,
            conf=Config.DETECTION_CONF_THRESHOLD,
            iou=Config.IOU_THRESHOLD,
            classes=[0],  # Only person class
            verbose=False
        )
        
        # Step 2: Pose Estimation (YOLO Pose)
        pose_results = self.models.yolo_pose(
            frame,
            conf=Config.DETECTION_CONF_THRESHOLD,
            verbose=False
        )
        
        metadata = []
        
        # Process tracking results
        if track_results[0].boxes is not None and len(track_results[0].boxes) > 0:
            boxes = track_results[0].boxes
            
            for idx in range(len(boxes)):
                # Get bbox
                bbox_xyxy = boxes.xyxy[idx].cpu().numpy()
                x1, y1, x2, y2 = map(float, bbox_xyxy)
                
                # Ensure bbox is within frame
                x1 = max(0, min(w, x1))
                y1 = max(0, min(h, y1))
                x2 = max(0, min(w, x2))
                y2 = max(0, min(h, y2))
                
                # Get track_id (local tracking ID)
                if boxes.id is not None:
                    track_id = int(boxes.id[idx].cpu().numpy())
                else:
                    track_id = idx  # Fallback if tracking fails
                
                # Get confidence score
                score = float(boxes.conf[idx].cpu().numpy())
                
                # Step 3: Extract keypoints from pose model
                kpts = []
                if pose_results[0].keypoints is not None:
                    # Find matching detection in pose results by IoU
                    pose_boxes = pose_results[0].boxes
                    if pose_boxes is not None:
                        for pose_idx in range(len(pose_boxes)):
                            pose_bbox = pose_boxes.xyxy[pose_idx].cpu().numpy()
                            
                            # Calculate IoU between tracking bbox and pose bbox
                            iou = self._calculate_iou(bbox_xyxy, pose_bbox)
                            
                            if iou > 0.5:  # Match found
                                kpts = self.extract_keypoints(
                                    pose_results[0].keypoints, 
                                    pose_idx
                                )
                                break
                
                # Step 4: Extract ReID features
                person_crop = frame[int(y1):int(y2), int(x1):int(x2)]
                reid_vec = self.models.extract_reid_features(person_crop)
                
                # Build metadata entry
                detection = {
                    'track_id': track_id,
                    'cls': 'person',
                    'score': round(score, 2),
                    'box_2d': [
                        round(x1, 1),
                        round(y1, 1),
                        round(x2, 1),
                        round(y2, 1)
                    ],
                    'reid_vec': reid_vec,
                    'kpts': kpts
                }
                
                metadata.append(detection)
        
        # Build final JSON structure
        frame_data = {
            'timestamp': round(timestamp, 3),
            'cam_id': Config.CAM_ID,
            'img_dim': [w, h],
            'metadata': metadata
        }
        
        return frame_data
    
    def _calculate_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Calculate IoU between two bounding boxes"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Calculate intersection area
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Calculate union area
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0


# ============================================================================
# VIDEO PROCESSOR
# ============================================================================
class VideoProcessor:
    """Process video and save frame JSONs"""
    
    def __init__(self, pipeline: DetectionPipeline):
        self.pipeline = pipeline
        
    def process_video(self,
                     video_path: str,
                     output_dir: Optional[str] = None,
                     save_video: bool = True) -> List[Dict[str, Any]]:
        """
        Process entire video
        
        Args:
            video_path: Path to input video
            output_dir: Directory to save JSON files
            save_video: Save annotated video
            
        Returns:
            List of all frame data
        """
        print(f"\n📹 Processing video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📊 Video info: {width}x{height} @ {fps:.2f}fps, {total_frames} frames")
        
        # Create output directory
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            print(f"📁 Output directory: {output_dir}")
        
        # Video writer
        video_writer = None
        if save_video:
            output_video_path = str(Path(output_dir).parent / 'annotated_video.mp4')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        # Process frames
        all_results = []
        frame_count = 0
        start_time = time.time()
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % Config.PROCESS_EVERY_N_FRAMES == 0:
                # Process frame
                frame_data = self.pipeline.process_frame(frame, frame_count, fps)
                all_results.append(frame_data)
                
                # Save JSON per frame
                if output_dir:
                    json_filename = f"frame_{frame_count:06d}.json"
                    json_path = Path(output_dir) / json_filename
                    
                    with open(json_path, 'w', encoding='utf-8') as f:
                        json.dump(frame_data, f, indent=2, ensure_ascii=False)
                
                # Draw annotations
                if video_writer:
                    annotated_frame = self._draw_annotations(frame, frame_data)
                    video_writer.write(annotated_frame)
                
                # Progress
                if frame_count % 30 == 0 or frame_count == 0:
                    elapsed = time.time() - start_time
                    fps_processing = (frame_count + 1) / elapsed if elapsed > 0 else 0
                    progress = (frame_count / total_frames) * 100
                    print(f"⏳ Frame {frame_count}/{total_frames} ({progress:.1f}%) | "
                          f"Speed: {fps_processing:.1f} fps | "
                          f"Detections: {len(frame_data['metadata'])}")
            
            frame_count += 1
        
        cap.release()
        if video_writer:
            video_writer.release()
            print(f"✅ Annotated video saved: {output_video_path}")
        
        # Summary
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time
        total_detections = sum(len(f['metadata']) for f in all_results)
        
        print(f"\n{'='*70}")
        print(f"✅ Processing complete!")
        print(f"{'='*70}")
        print(f"Total frames processed: {len(all_results)}")
        print(f"Total detections: {total_detections}")
        print(f"Processing time: {total_time:.2f}s")
        print(f"Average FPS: {avg_fps:.2f}")
        print(f"{'='*70}\n")
        
        return all_results
    
    def _draw_annotations(self, frame: np.ndarray, frame_data: Dict) -> np.ndarray:
        """Draw bboxes, track IDs, and keypoints on frame"""
        annotated = frame.copy()
        
        # Define colors for track IDs
        colors = [
            (0, 255, 0),    # Green
            (255, 0, 0),    # Blue
            (0, 0, 255),    # Red
            (255, 255, 0),  # Cyan
            (255, 0, 255),  # Magenta
            (0, 255, 255),  # Yellow
        ]
        
        for detection in frame_data['metadata']:
            track_id = detection['track_id']
            score = detection['score']
            box = detection['box_2d']
            kpts = detection['kpts']
            
            # Color based on track_id
            color = colors[track_id % len(colors)]
            
            # Draw bbox
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Draw track ID and score
            label = f"ID:{track_id} ({score:.2f})"
            cv2.putText(annotated, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw keypoints
            keypoint_colors = {
                'nose': (255, 0, 0),
                'l_ear': (0, 255, 255),
                'r_ear': (0, 255, 255),
                'l_shoulder': (255, 255, 0),
                'r_shoulder': (255, 255, 0)
            }
            
            for kpt in kpts:
                kpt_name = kpt['name']
                x, y = map(int, kpt['xy'])
                kpt_color = keypoint_colors.get(kpt_name, (255, 255, 255))
                cv2.circle(annotated, (x, y), 5, kpt_color, -1)
                cv2.circle(annotated, (x, y), 7, (255, 255, 255), 1)
        
        # Draw frame info
        info_text = f"Frame: {int(frame_data['timestamp'] * cap.get(cv2.CAP_PROP_FPS))} | " \
                   f"Time: {frame_data['timestamp']:.2f}s | " \
                   f"Persons: {len(frame_data['metadata'])}"
        cv2.putText(annotated, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return annotated


# ============================================================================
# REDIS PUBLISHER (Placeholder)
# ============================================================================
class RedisPublisher:
    """
    Redis publisher for streaming JSON data
    
    Usage:
        publisher = RedisPublisher(host='localhost', port=6379)
        publisher.publish('tracking:raw', json_data)
    """
    
    def __init__(self, host: str = 'localhost', port: int = 6379):
        """
        Initialize Redis connection
        
        Note: Requires redis-py: pip install redis
        """
        try:
            import redis
            self.redis_client = redis.Redis(host=host, port=port, decode_responses=True)
            self.redis_client.ping()
            print(f"✅ Connected to Redis at {host}:{port}")
        except ImportError:
            print("⚠️  Redis not installed. Install with: pip install redis")
            self.redis_client = None
        except Exception as e:
            print(f"⚠️  Could not connect to Redis: {e}")
            self.redis_client = None
    
    def publish(self, channel: str, data: Dict) -> bool:
        """
        Publish JSON data to Redis channel
        
        Args:
            channel: Redis channel name (e.g., 'tracking:raw')
            data: Dictionary to publish as JSON
            
        Returns:
            True if published successfully
        """
        if self.redis_client is None:
            return False
        
        try:
            json_str = json.dumps(data, ensure_ascii=False)
            self.redis_client.publish(channel, json_str)
            return True
        except Exception as e:
            print(f"❌ Failed to publish to Redis: {e}")
            return False


# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    """Main execution function"""
    
    print("="*70)
    print("🚀 AI PIPELINE: DETECT → TRACK → POSE → REID")
    print("="*70)
    
    # Initialize models
    model_manager = ModelManager()
    
    # Create pipeline
    pipeline = DetectionPipeline(model_manager)
    
    # Create processor
    processor = VideoProcessor(pipeline)
    
    # ========================================================================
    # CONFIGURE PATHS
    # ========================================================================
    video_input = '/content/drive/MyDrive/input_video.mp4'  # ⚠️ CHANGE THIS
    output_dir = Config.OUTPUT_DIR
    
    # Process video
    results = processor.process_video(
        video_path=video_input,
        output_dir=output_dir,
        save_video=Config.SAVE_ANNOTATED_VIDEO
    )
    
    # Optional: Publish to Redis
    # publisher = RedisPublisher(host='localhost', port=6379)
    # for frame_data in results:
    #     publisher.publish('tracking:raw', frame_data)
    
    print(f"\n✅ All done! Check output at: {output_dir}")


if __name__ == "__main__":
    main()

import unittest
import numpy as np
import os
import sys
import json

# Ensure project root is in python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracker import calculate_iou, Track, Tracker
from faiss_index import FAISSIndex
from recognize import FaceRecognizer

class TestTracker(unittest.TestCase):
    def test_calculate_iou(self):
        # 1. Perfect overlap
        box1 = [10, 10, 50, 50]
        box2 = [10, 10, 50, 50]
        self.assertAlmostEqual(calculate_iou(box1, box2), 1.0)
        
        # 2. No overlap
        box3 = [60, 60, 100, 100]
        self.assertAlmostEqual(calculate_iou(box1, box3), 0.0)
        
        # 3. Partial overlap (quarter area)
        # box1 area = 40*40 = 1600
        # box4 area = 40*40 = 1600
        # intersection = [30, 30, 50, 50] -> 20*20 = 400
        # union = 1600 + 1600 - 400 = 2800
        # IoU = 400 / 2800 = 1/7 = 0.142857
        box4 = [30, 30, 70, 70]
        self.assertAlmostEqual(calculate_iou(box1, box4), 1/7)

    def test_track_class_stabilization_and_skip(self):
        track = Track(track_id=1, bbox=[10, 10, 50, 50], initial_label="Unknown")
        
        # At first, identity is not stable
        self.assertFalse(track.stable_identity)
        self.assertEqual(track.label, "Unknown")
        
        # Add some votes for "Shyam"
        track.update([10, 10, 50, 50], "Shyam")
        track.update([10, 10, 50, 50], "Shyam")
        track.update([10, 10, 50, 50], "Shyam")
        
        # Majority is Shyam (3 votes out of 3, which is 100% and >= 3 votes)
        # Stable identity should trigger
        self.assertTrue(track.stable_identity)
        self.assertEqual(track.label, "Shyam")
        
        # Test recognition skip logic
        # Once stable identity is active and consecutive matches > 5
        for _ in range(5):  # Total consecutive matches = 6
            track.update([10, 10, 50, 50], "Shyam")
            
        # The next call to should_skip_recognition should be False (first evaluation sets skip counter to 10)
        self.assertFalse(track.should_skip_recognition)
        # For the next 10 frames, it should be True
        for i in range(10):
            self.assertTrue(track.should_skip_recognition)
        # Then it should be False again
        self.assertFalse(track.should_skip_recognition)

    def test_tracker_association(self):
        tracker = Tracker(max_age=5, min_iou=0.3)
        
        # Frame 1: Initial detection
        detections = [{'bbox': [10, 10, 50, 50], 'label': 'Unknown'}]
        tracks = tracker.update(detections)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, 1)
        self.assertEqual(tracks[0].label, "Unknown")
        
        # Frame 2: Person moves slightly (first "Shyam" label, tie-break situation)
        detections = [{'bbox': [12, 12, 52, 52], 'label': 'Shyam'}]
        tracks = tracker.update(detections)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, 1)
        
        # Frame 3: Another match to establish "Shyam" as majority (2 votes Shyam vs 1 vote Unknown)
        detections = [{'bbox': [11, 11, 51, 51], 'label': 'Shyam'}]
        tracks = tracker.update(detections)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, 1)
        self.assertEqual(tracks[0].label, "Shyam")

        # Frame 4: Person disappears
        tracks = tracker.update([])
        self.assertEqual(len(tracks), 0) # No active tracks in current frame
        self.assertEqual(len(tracker.tracks), 1) # Track is still kept in memory (missing_count=1)
        
        # Frame 5..9: Wait for max_age expiry
        for _ in range(5):
            tracker.update([])
            
        # Track should be cleaned up
        self.assertEqual(len(tracker.tracks), 0)

class TestFAISSIndex(unittest.TestCase):
    def test_index_crud(self):
        index = FAISSIndex(dimension=8)
        
        # Generate dummy embeddings
        embeddings = np.random.rand(5, 8).astype('float32')
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / norms
        
        index.add_embeddings(embeddings)
        self.assertEqual(index.total_count, 5)
        
        # Search exact match
        query = embeddings[2]
        distances, indices = index.search(query, k=1)
        
        # L2 distance to itself should be 0.0
        self.assertAlmostEqual(distances[0], 0.0, places=5)
        self.assertEqual(indices[0], 2)
        
        # Test save and load
        temp_path = "database/temp_test.index"
        index.save(temp_path)
        
        loaded_index = FAISSIndex(dimension=8)
        loaded_index.load(temp_path)
        self.assertEqual(loaded_index.total_count, 5)
        
        # Clean up
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == '__main__':
    unittest.main()

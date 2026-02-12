from ultralytics import YOLO
import numpy as np
import math

model = YOLO("yolov8n-pose.pt")

keypoint_names = [
    "nose","left_eye","right_eye","left_ear","right_ear",
    "left_shoulder","right_shoulder",
    "left_elbow","right_elbow",
    "left_wrist","right_wrist",
    "left_hip","right_hip",
    "left_knee","right_knee",
    "left_ankle","right_ankle"
]

def compute_angle(a, b, c):
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.degrees(np.arccos(cosine))
    return angle

def score_knee(angle):
    if 120 <= angle <= 140:
        return 50
    elif 100 <= angle < 120 or 140 < angle <= 160:
        return 30
    else:
        return 10

def analyze_image(image_path):

    results = model(image_path)
    keypoints = results[0].keypoints.xy[0].cpu().numpy()
    pose_dict = {name: keypoints[i] for i, name in enumerate(keypoint_names)}

    left_angle = compute_angle(
        pose_dict["left_hip"],
        pose_dict["left_knee"],
        pose_dict["left_ankle"]
    )

    right_angle = compute_angle(
        pose_dict["right_hip"],
        pose_dict["right_knee"],
        pose_dict["right_ankle"]
    )

    left_score = score_knee(left_angle)
    right_score = score_knee(right_angle)

    symmetry_diff = abs(left_angle - right_angle)
    sym_score = 20 if symmetry_diff <= 10 else 0

    total = left_score + right_score + sym_score
    final_score = round((total / 120) * 100, 2)

    strengths = []
    improvements = []

    if final_score >= 70:
        strengths.append("Good depth in araimandi.")
    else:
        improvements.append("Increase knee bend depth.")

    if symmetry_diff <= 10:
        strengths.append("Balanced knee alignment.")
    else:
        improvements.append("Work on keeping both knees equally bent.")

    return {
        "overall_score": final_score,
        "pose_breakdown": {"araimandi": final_score},
        "strengths": strengths,
        "areas_of_improvement": improvements
    }

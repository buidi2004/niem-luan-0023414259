"""AI auto-labeling steps 0-5: GPS anchor, JM, physics, GMM, teacher, self-training."""

from labeling.features import physical_feature_stack
from labeling.gmm_cluster import weak_labels_from_gmm
from labeling.jm_distance import jm_matrix, merge_pairs_below
from labeling.physics_rules import paint_easy_classes
from labeling.self_training import self_train_rounds
from labeling.teacher_student import student_feature_stack, teacher_weak_labels, train_teacher

__all__ = [
    "physical_feature_stack",
    "jm_matrix",
    "merge_pairs_below",
    "paint_easy_classes",
    "weak_labels_from_gmm",
    "train_teacher",
    "teacher_weak_labels",
    "student_feature_stack",
    "self_train_rounds",
]

import os
import cv2
import random
import numpy as np
import tensorflow as tf
import mediapipe as mp
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, LSTM, TimeDistributed, GlobalMaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import plot_model
import matplotlib.pyplot as plt
from tqdm import tqdm

# Initialize MediaPipe
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5)

# ======================
# SETUP AND CONFIGURATION
# ======================
# Set random seed for reproducibility
seed_constant = 42
np.random.seed(seed_constant)
random.seed(seed_constant)
tf.random.set_seed(seed_constant)
os.environ['PYTHONHASHSEED'] = str(seed_constant)

# Define dataset path and classes
DATASET_DIR = r'C:\Users\User\Desktop\HMDB'
CLASSES_LIST = os.listdir(DATASET_DIR)

# Constants
IMAGE_HEIGHT, IMAGE_WIDTH = 64, 96
SEQUENCE_LENGTH = 20

# ======================
# ENHANCED PREPROCESSING
# ======================
def apply_nlm_denoising(frame):
    """Apply Non-Local Means denoising"""
    frame_8bit = np.clip(frame * 255, 0, 255).astype('uint8')
    denoised = cv2.fastNlMeansDenoisingColored(frame_8bit, None, h=10, hColor=10, templateWindowSize=7, searchWindowSize=21)
    return denoised.astype('float32') / 255.0

def apply_background_subtraction(frame):
    """Apply MOG2 background subtraction"""
    fg_mask = cv2.createBackgroundSubtractorMOG2().apply((frame * 255).astype('uint8'))
    return cv2.bitwise_and(frame, frame, mask=fg_mask)

def extract_mediapipe_keypoints(frame):
    """Extract skeletal keypoints using MediaPipe"""
    results = pose.process(cv2.cvtColor((frame * 255).astype('uint8'), cv2.COLOR_BGR2RGB))
    if results.pose_landmarks:
        return np.array([[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark]).flatten()
    return np.zeros(33*3)  # 33 keypoints * 3 coordinates

def enhanced_frames_extraction(video_path):
    """Enhanced frame processing pipeline"""
    frames_list = []
    keypoints_list = []
    video_reader = cv2.VideoCapture(video_path)
    
    video_frames_count = int(video_reader.get(cv2.CAP_PROP_FRAME_COUNT))
    skip_frames_window = max(int(video_frames_count / SEQUENCE_LENGTH), 1)

    for frame_counter in range(SEQUENCE_LENGTH):
        video_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_counter * skip_frames_window)
        success, frame = video_reader.read()

        if not success:
            break

        # Base processing
        resized_frame = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
        normalized_frame = resized_frame / 255
        
        # Enhanced processing
        denoised_frame = apply_nlm_denoising(normalized_frame)
        bg_subtracted = apply_background_subtraction(denoised_frame)
        keypoints = extract_mediapipe_keypoints(denoised_frame)
        
        # Combine visual features
        combined_frame = cv2.addWeighted(denoised_frame, 0.7, bg_subtracted, 0.3, 0)
        frames_list.append(combined_frame)
        keypoints_list.append(keypoints)

    video_reader.release()
    return np.array(frames_list), np.array(keypoints_list)

# ======================
# CGAN-BASED AUGMENTATION
# ======================
def cgan_augmentation(features, keypoints, labels, num_augmented_samples_per_class=5):
    """Class-balanced augmentation with geometric transformations"""
    augmented_features = []
    augmented_keypoints = []
    augmented_labels = []
    num_classes = len(CLASSES_LIST)
    
    for class_idx in range(num_classes):
        class_mask = np.argmax(labels, axis=1) == class_idx
        class_samples = features[class_mask]
        class_keypoints = keypoints[class_mask]
        
        if len(class_samples) == 0:
            continue
            
        for _ in range(num_augmented_samples_per_class):
            sample_idx = np.random.randint(0, len(class_samples))
            
            # Apply transformations to frames
            augmented_sample = []
            for frame in class_samples[sample_idx]:
                if np.random.rand() > 0.5:
                    frame = cv2.flip(frame, 1)
                
                angle = np.random.uniform(-5, 5)
                M = cv2.getRotationMatrix2D((IMAGE_WIDTH/2, IMAGE_HEIGHT/2), angle, 1)
                frame = cv2.warpAffine(frame, M, (IMAGE_WIDTH, IMAGE_HEIGHT))
                
                frame = np.clip(frame * np.random.uniform(0.9, 1.1), 0, 1)
                augmented_sample.append(frame)
            
            # Apply corresponding transformations to keypoints
            augmented_kp = class_keypoints[sample_idx].reshape(-1, 3)
            if np.random.rand() > 0.5:  # Flip x-coordinates if frame was flipped
                augmented_kp[:, 0] = 1 - augmented_kp[:, 0]
            
            augmented_features.append(np.array(augmented_sample))
            augmented_keypoints.append(augmented_kp.flatten())
            augmented_labels.append(labels[class_mask][0])
    
    return np.array(augmented_features), np.array(augmented_keypoints), np.array(augmented_labels)

# ======================
# MAIN TRAINING PIPELINE
# ======================
print("\nLoading and processing HMDB dataset...")
features, keypoints, labels = [], [], []

for class_idx, class_name in enumerate(tqdm(CLASSES_LIST)):
    class_path = os.path.join(DATASET_DIR, class_name)
    for file_name in os.listdir(class_path):
        video_path = os.path.join(class_path, file_name)
        frames, kps = enhanced_frames_extraction(video_path)
        if len(frames) == SEQUENCE_LENGTH:
            features.append(frames)
            keypoints.append(kps)
            labels.append(class_idx)

features = np.array(features)
keypoints = np.array(keypoints)
one_hot_encoded_labels = to_categorical(labels)

print("\nApplying CGAN-based augmentation...")
aug_features, aug_keypoints, aug_labels = cgan_augmentation(features, keypoints, one_hot_encoded_labels)

# Combine original and augmented data
final_features = np.concatenate([features, aug_features])
final_keypoints = np.concatenate([keypoints, aug_keypoints])
final_labels = np.concatenate([one_hot_encoded_labels, aug_labels])

# Shuffle and split
shuffle_idx = np.random.permutation(len(final_features))
features_train, features_test = np.split(np.array(final_features)[shuffle_idx], [int(0.75*len(final_features))])
kp_train, kp_test = np.split(np.array(final_keypoints)[shuffle_idx], [int(0.75*len(final_features))])
labels_train, labels_test = np.split(np.array(final_labels)[shuffle_idx], [int(0.75*len(final_features))])

# ======================
# MODEL ARCHITECTURE (Same structure with enhanced inputs)
# ======================
def create_LRCN_model():
    # Visual pathway
    visual_input = tf.keras.Input(shape=(SEQUENCE_LENGTH, IMAGE_HEIGHT, IMAGE_WIDTH, 3))
    x = TimeDistributed(Conv2D(64, (4,4), padding='same', activation='relu'))(visual_input)
    x = TimeDistributed(MaxPooling2D((4,4)))(x)
    x = TimeDistributed(Dropout(0.3))(x)
    
    x = TimeDistributed(Conv2D(128, (4,4), padding='same', activation='relu'))(x)
    x = TimeDistributed(MaxPooling2D((4,4)))(x)
    x = TimeDistributed(Dropout(0.3))(x)

    x = TimeDistributed(Conv2D(256, (4,4), padding='same', activation='relu'))(x)
    x = TimeDistributed(MaxPooling2D((4,4)))(x)
    x = TimeDistributed(Dropout(0.3))(x)

    x = TimeDistributed(Conv2D(512, (4,4), padding='same', activation='relu'))(x)
    x = TimeDistributed(MaxPooling2D((4,4)))(x)
    x = TimeDistributed(Dropout(0.3))(x)
    
    x = TimeDistributed(Conv2D(256, (2,2), padding='same', activation='relu'))(x)
    visual_features = TimeDistributed(GlobalMaxPooling2D())(x)
    
    # Keypoint pathway
    kp_input = tf.keras.Input(shape=(SEQUENCE_LENGTH, 99))
    y = LSTM(128, return_sequences=True)(kp_input)
    kp_features = LSTM(128)(y)
    
    # Combined model
    combined = tf.keras.layers.concatenate([visual_features, kp_features])
    z = LSTM(256, return_sequences=True, kernel_regularizer=tf.keras.regularizers.l2(0.1))(combined)
    z = Flatten()(z)
    outputs = Dense(len(CLASSES_LIST), activation='softmax')(z)
    
    model = tf.keras.Model(inputs=[visual_input, kp_input], outputs=outputs)
    model.summary()
    return model

print("\nCreating LRCN model...")
LRCN_model = create_LRCN_model()
plot_model(LRCN_model, to_file='LRCN_model_structure_plot.png', show_shapes=True)

# ======================
# MODEL TRAINING
# ======================
early_stopping_callback = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
LRCN_model.compile(loss='categorical_crossentropy', optimizer='Adam', metrics=["accuracy"])

print("\nTraining model...")
LRCN_model_training_history = LRCN_model.fit(
    x=[features_train, kp_train],
    y=labels_train,
    epochs=150,
    batch_size=32,
    validation_data=([features_test, kp_test], labels_test),
    callbacks=[early_stopping_callback]
)
y_pred = model.predict(features_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(labels_test, axis=1)




# ======================
# EVALUATION AND SAVING
# ======================
plt.figure(figsize=(12,10))
sns.heatmap(confusion_matrix(y_true, y_pred_classes), 
            annot=True, fmt='d', 
            xticklabels=CLASSES_LIST,
            yticklabels=CLASSES_LIST)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()
print("\nEvaluating model...")
model_evaluation_history = LRCN_model.evaluate([features_test, kp_test], labels_test)

print("\nSaving model...")
LRCN_model.save(r'C:\Users\User\Desktop\HAR2\LRCN_Conv_LSTM_64_150_DEF.h5')
print("Training completed and model saved successfully!")
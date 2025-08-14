import os
from ultralytics import YOLO
import yaml
import shutil

# Create a YAML file with your dataset configuration
def create_dataset_yaml(yaml_path):
    data = {
        'path': 'C:/poorna/acce/upgradeaccident/accident_data/dataset',
        'train': 'train/images',
        'val': 'val/images',
        'names': {
            0: 'person',
            1: 'bicycle',
            2: 'car',
            3: 'motorcycle',
            5: 'bus',
            7: 'truck',
            80: 'accident'
        }
    }
    
    with open(yaml_path, 'w') as file:
        yaml.dump(data, file)
    
    print(f"Dataset YAML file created at: {yaml_path}")

def train_yolov8_model():
    # Define paths
    project_dir = "C:/poorna/acce/upgradeaccident/accident_data"
    dataset_dir = os.path.join(project_dir, "dataset")
    yaml_path = os.path.join(project_dir, "dataset.yaml")
    
    # Create dataset YAML file
    create_dataset_yaml(yaml_path)
    
    # Load a pre-trained YOLOv8x model
    model = YOLO('yolov8x.pt')
    
    # Set training parameters
    epochs = 100  # Number of training epochs
    batch_size = 8  # Reduced batch size for CPU training
    imgsz = 640  # Image size
    
    # Train the model
    print("Starting model training...")
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        patience=20,  # Early stopping patience
        save=True,  # Save checkpoints
        device='cpu',  # Use CPU instead of GPU
        project=os.path.join(project_dir, "runs"),
        name="accident_detection",
        pretrained=True,
        optimizer='Adam',
        lr0=0.001,  # Initial learning rate
        lrf=0.01,  # Final learning rate
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        save_period=10,  # Save checkpoint every x epochs
        exist_ok=True,
        verbose=True
    )
    
    # Get the path to the best trained model
    best_model_path = results.best
    
    # Copy and rename the best model
    final_model_path = os.path.join(project_dir, "best_accident_model.pt")
    shutil.copy(best_model_path, final_model_path)
    
    print(f"Training completed. Best model saved to: {final_model_path}")
    
    # Validate the model on the validation dataset
    val_results = model.val(data=yaml_path)
    print("Validation results:")
    print(f"mAP50-95: {val_results.box.map}")
    print(f"mAP50: {val_results.box.map50}")
    print(f"Precision: {val_results.box.p}")
    print(f"Recall: {val_results.box.r}")
    
    return final_model_path

def test_trained_model(model_path, test_image_path=None):
    # Load the trained model
    model = YOLO(model_path)
    
    if test_image_path:
        # Run inference on a test image
        results = model.predict(test_image_path, conf=0.25, save=True)
        print(f"Prediction completed. Results saved.")
    else:
        print("No test image provided. Skipping inference test.")

if __name__ == "__main__":
    # Train the model
    trained_model_path = train_yolov8_model()
    
    # Uncomment and set a test image path to test your model
    # test_image_path = "C:/poorna/acce/upgradeaccident/accident_data/dataset/val/images/your_test_image.jpg"
    # test_trained_model(trained_model_path, test_image_path)
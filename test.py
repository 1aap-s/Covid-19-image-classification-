import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from model import SimpleCNN
from data_loader import train_loader, val_loader, test_loader


#DEVICE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)


#CONFIGURATION 

MODEL_PATH = "covid_cnn.pth"

EPOCHS = 20
LEARNING_RATE = 0.001


#TRAINING FUNCTION

def train_model(model):

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_accuracy = 0.0

    for epoch in range(EPOCHS):

        model.train()
        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Validation
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Loss: {running_loss / len(train_loader):.4f} "
            f"Validation Accuracy: {val_accuracy:.2f}%"
        )

        # Save best model
        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy

            torch.save(model.state_dict(), MODEL_PATH)

            print("Best model saved!")


#LOAD MODEL FUNCTION

def load_model(model):

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    # Supports both a plain state_dict and a wrapped checkpoint
    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)

    print("\nPretrained model loaded successfully!")


#TEST FUNCTION

def evaluate_model(model):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    correct = 0
    total = 0
    test_loss = 0.0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            test_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print("\n========== TEST RESULTS ==========")
    print(f"Test Loss: {test_loss / len(test_loader):.4f}")
    print(f"Correct Predictions: {correct}/{total}")
    print(f"Test Accuracy: {accuracy:.2f}%")
    print("==================================")


#MAIN

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="COVID-19 CNN Model Testing"
    )

    parser.add_argument(
        "--mode",
        choices=["load", "fresh"],
        default="load",
        help="Load an existing model or train a fresh model"
    )

    args = parser.parse_args()

    model = SimpleCNN().to(device)

    if args.mode == "fresh":

        print("\nTraining a fresh CNN model...\n")

        train_model(model)

        # Load the best saved checkpoint before testing
        load_model(model)

    else:

        print("\nLoading existing CNN model...\n")

        load_model(model)

    evaluate_model(model)

# AI-based-masking-of-bones
AI based masking of bones in clinical CT images

# 🧊 3D Segmentation Pipeline (VNet)

This repository provides a configurable pipeline for **3D image segmentation** using a VNet-based architecture.  
The workflow is fully controlled via JSON configuration files.

---

## 🔍 Overview

The pipeline consists of three main stages:

1. **Data Preparation** – preprocess and split input data  
2. **Training** – train the segmentation model  
3. **Testing** – run a test on a trained model  
4. **Slicing** – run slicing on the prediciton and save the color encoded slices
5. **Zipping** - optional step if downloading is needed (zips the slices)

Each stage is controlled by its own configuration file.

---

## ▶️ Start Up Commands

The following command can be used in the differnt stages to run the VNet including its preconfigurations:

1. **Data Preparation**:  
`python main.py --phase generate`  
`python main.py --phase generate --generator_config_json ./configs/generator_random.json`  
`python main.py --phase generate --generator_config_json ./configs/generator_sizes.json`
2. **Training**  
`python main.py --phase train --config_json ./configs/main_config.json --generator_config_json ./configs/generator.json`  
`python main.py --phase train --config_json ./configs/main_config.json --generator_config_json ./configs/generator_random.json`  
3. **Testing**  
`python main.py --phase test --config_json ./configs/test_config.json --generator_config_json ./configs/generator.json`  
`python main.py --phase test --config_json ./configs/test_config.json --generator_config_json ./configs/generator_random.json`  
4. **Slicing**  
`python main.py --phase generate_2d_slices --config_json ./configs/slicing_config_random.json --generator_config_json ./configs/generator_random.json`  
`python main.py --phase generate_2d_slices --config_json ./configs/slicing_config_worst.json --generator_config_json ./configs/generator_random.json`
5. **Zipping (optional)**
`python zipping.py --zip_folder slicing/final_model`

Each stage is controlled by its own configuration file.

---

## 📁 Project Structure
```
AI-based-masking-of-bones/
├── configs/                        # Folder for all config files
│   ├── generator.json              # Config for generating new images for training/testing from the original
│   ├── generator_random.json       # Config for generating random patch samples from the training dataset
│   ├── generator_sizes.json        # Config for printing the size of every image and its object
│   ├── main_config.json            # Config for training the model
│   ├── slicing_config_random.json  # Config for slicing a random test image
│   ├── slicing_config_worst.json   # Config for slicing the worst test image (lowest avg. class accuracy)
│   └── test_config.json            # Config if extra testing is wanted after training has been finished
├── Paper/                          # Paper of the project including all figures used in it
│   ├── Data_Science_Project.pdf    # Final paper
│   ├── CNNvsFCN.drawio             # Source of the CNN vs. FCN figure
│   ├── FCN.jpg                     # FCN figure
│   ├── confusion_matrix.png        # Confusion matrix of the test results
│   ├── epoch_*.png                 # Training/testing graphs (accuracy, loss, mean IoU) created with graphing.Rmd
│   └── vnet_example.png            # Example illustration of the VNet
├── Poster/                         # Poster of the project
│   ├── Final_Poster.pdf            # Final poster
│   ├── Final_Poster.sla            # Scribus source of the final poster
│   ├── Poster_Template_Scribus/    # Scribus poster template including fonts and color profiles
│   └── ...                         # Older poster versions, templates and slice images used in the poster
├── slicing/                        # Output of the slicing process (color encoded slices)
│   ├── random/                     # Slices (ground truth, prediction, adapted prediction) of a random test image
│   ├── worst/                      # Slices (ground truth, prediction, adapted prediction) of the worst test image
│   ├── random_slices.csv           # Metrics (accuracy, mean IoU, dice score, ...) of every extracted random slice
│   └── worst_slices.csv            # Metrics (accuracy, mean IoU, dice score, ...) of every extracted worst slice
├── Callbacks.py                    # Python code to define all Callbacks which are used to save data during the training or testing process
├── graphing.Rmd                    # R code to draw graphs from the training and testing output
├── Helper.py                       # Python code to define helper functions needed by the training and testing process
├── Image8.py                       # Python code to define an Image with all its data (including the voxel array)
├── ImageGenerator.py               # Python code to define functions to generate the images for training and testing from the original
├── LICENSE                         # License of the project
├── main.py                         # General starting point of the model
├── Patching.py                     # Python code to define the necessary functions which are used by training/testing for the patching of the whole image
├── RandomPatchCallbacks.py         # Python code to define all Callbacks which are used to save data during the training or testing process. This python file is used only if random sample extraction is activated
├── README.md                       # Readme to illustrate a general documentation
├── requirements.txt                # Requirements needed to run the code, includes all pip installations
├── Slicing.py                      # Python code to define all functions needed for the slicing process
├── Testing.py                      # Python code to define all functions needed for the testing process
├── Training.py                     # Python code to define all functions needed for the training process
├── VNet10.py                       # Python code to define the archtecture of the used VNet
└── zipping.py                      # Python code to zip directories to have a fast download from jupyterlab
```

---

## ⚙️ Configuration Files

### 1. Data Configuration (`generator.json` / `generator_random.json` / `generator_sizes.json`)

Controls preprocessing and dataset splitting. All three files share the same keys and differ mainly in `Method` (and the directories for `generate_random`):
- `generator.json` – `Method: generate`, splits and resizes the original images into train/test images
- `generator_random.json` – `Method: generate_random`, creates random patch samples from `train_images` in `train_images_random`
- `generator_sizes.json` – `Method: sizes`, prints the size of every image and its object

```json
{
  "Directories": {
    "BaseDirectory": null,
    "InputDirectory": ..., // Directory name of the original training directory (string)
    "TrainDirectory": ..., // Directory name, where the training images are saved (string)
    "TestDirectory": ... // Directory name, where the test images are saved (string)
  },
  "Settings": {
    "Method": ..., // Defines the method that should be executed. Possibilities: generate/generate_random/sizes.
    "Downsampling": ..., // Definition of a downsampling factor if wanted, should be 1 if not used (int)
    "OrderName": ..., // Definition how voxels should be interpolated when downsampling is active (string)
    "ResizeTo": ..., // How much the image should be changed in size.
    "PatchSize": ..., // Patch size, defining the size of one patch that traverses the total image e.g: [64, 64, 64] (array)
    "TrainDataSize": ..., // Size of the training set (int 0-1)
    "Seed": ... // Seed that should be used in the project for reproducibility (int)
  },
  "RandomGeneratorSpecifics": {
        "ZeroMaxPercentage": ..., // Defines the max percentage of background voxels in an image to be accepted. This is needed for FgPatchesPercentage amount of the images (float 0-1)
        "RetryAmount": ..., // Defines the number retries that are done if the cut out sample does have more zeros in the image than the percentage defined in ZeroMaxPercentage (int), If retryAmount is reached --> a log message shows up that image"number" was not created. To avoid endless loops. 
        "FgPatchesPercentage": ..., // Defines the percentage for the amount of sample images where there have to be less zeros in the image than ZeroMaxPercentage defines
        "TrainSamples": ... // Defines the number of train samples that are tried to be created from the original train dataset in the new traing dataset directory
    }
}
```
### 2. Training Configuration (`main_config.json`)

Controls training and inbetween testing if wanted.

```json
{
  "ProjectName": ..., // Project name configuration (string)
  "Settings": {
    "ModelName": ..., // Name of the model, used to generate directories (string)
    "SegmentationClasses": ..., // Segmentation classes of the output e.g.: [0,1,2] (array)
    "InputChannels": ..., // Should be 1 as we are working with black and white images (int)
    "BatchSize": ..., // Batch size, defining how many images are processed at once
    "Testing": ..., // Testing which is done during the training process either full/end/not (string), not = no testing is executed, end = test run only after the last patch, full = test after every patch
    "SummaryLogDir": ..., // Directory where the results is saved like csvs and confusion matrix (string)
    "Network": {
      "Epochs": ..., // Training epochs of the netowrk (int)
      "Dropout": ..., // Should dropout be used (boolean)
      "DropoutRate": ..., // Defines the dropoutrat if "Dropout" is true (float 0-1)
      "Initializer": ..., // Defines the initializer either normal/xavier/he/orthogonal (string)
      "Loss": ..., // Defines the loss either DiceLossCategoricalCrossentropyLoss/CategoricalCrossentropyLoss/DiceLoss (string)
      "ActivationFunction": ..., // Defines the activation function either prelu/lrelu/sigmoid/tanh/softmax/relu (string)
      "NetworkSavingRange": ..., // The epoch range in which the network is saved. If equal to epochs then at the end of every patch (int)
      "NetworkSavingPath": ..., // Directory where the network is saved as keras file (string)
      "ExistingModel": ..., // If training should be resumed from an exisiting model a path needs to be added here (string)
      "Optimizer": {
        "Name": ..., // Defines the optimizer either SGD/Adam/RMSprop/Adagrad (string)
        "LearningRate": ..., // Learning rate used in the model training (int 0-1)
      }
    }
  }
}
```

### 3. Testing Configuration (`test_config.json`)

Controls testing, after training has been finished.

```json
{
  "ProjectName": ..., // Project name configuration (string)
  "Settings": {
    "ModelName": ..., // Name of the model, used to generate directories (string)
    "SegmentationClasses": ..., // segmentation classes of the output e.g.: [0,1,2] (array)
    "PatchSize": ..., // Patch size, defining the size of one patch that traverses the total image e.g: [64, 64, 64] (array)
    "SummaryLogDir": ..., // Directory where the results is saved like csvs and confusion matrix (string)
    "TestFrequency": ..., // Defines after which patch testing should be analyzed (this is not applied for the final model training and testing). If training would not have been done on "random" patches, but on patch by patch training, it defines at which training patch model a test run should run
    "Network": {
      "ActivationFunction": ..., // Defines the activation function either prelu/lrelu/sigmoid/tanh/softmax/relu (string)
      "NetworkSavingPath": ..., // Directory where the trained networks are saved (string)
      "ExistingModel":  ..., // Defines the model the tests should be executed with (string)
    }
  }
}
```

### 4. Slicing Configuration (`slicing_config_random.json` / `slicing_config_worst.json`)

Controls the slicing of a predicted test image into 2D color encoded slices, after training has been finished.
Both files share the same keys: `slicing_config_random.json` extracts random slices, `slicing_config_worst.json` extracts the worst slices (`SelectWorstSlices`).

```json
{
  "ProjectName": ..., // Project name configuration (string)
  "Settings": {
    "ModelName": ..., // Name of the model, used to generate directories (string)
    "SegmentationClasses": ..., // Segmentation classes of the output e.g.: [0,1,2] (array)
    "SlicingWorstImage": ..., // If true the worst image regarding avg. class accuracies is chosen, else a random image is chosen (boolean)
    "SelectWorstSlices": ..., // If true the slices with the most wrongly predicted voxels are extracted (saved in worst_slices.csv), else random slices are extracted (saved in random_slices.csv) (boolean)
    "SlicingAmount": ..., // Defines how many slices should be extracted from the image (int)
    "ShowWrongPixels": ..., // Defines if wrongly detected pixels should be colored differently in an additional adapted prediction slice (boolean)
    "Axis": ..., // Axes along which the image is cut into slices e.g.: [1] or [0, 1, 2] (array)
    "NoEmpty": ..., // If true slices without any foreground in the ground truth are skipped, only used if SelectWorstSlices is true (boolean)
    "SummaryLogDir": ..., // Directory where the results are saved like csvs and confusion matrix (string)
    "SlicingDir": ..., // Defines the directory where the images of the slices should be saved to (string)
    "Network": {
      "NetworkSavingPath": ..., // Directory where the trained networks are saved (string)
      "ExistingModel": ..., // Defines the model the slicing should be executed with (string)
    }
  }
}
```


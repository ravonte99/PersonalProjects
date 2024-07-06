import os
import pytorch 
import pandas 
import numpy as np 
import torchvision
import torchvision.transforms as transforms
import h5py 


def loadCIFAR100():
    """
    Load the CIFAR-100 dataset and save it to an HDF5 file if it doesn't already exist.

    This function downloads the CIFAR-100 dataset using torchvision, transforms the images,
    and saves the dataset into an HDF5 file named 'cifar100'. The function checks if the
    'cifar100' file already exists to avoid redundant downloads and saves.

    The images are normalized using the specified mean and standard deviation values.

    Transformations:
        - Convert images to tensors
        - Normalize images with mean (0.5071, 0.4867, 0.4408) and std (0.2675, 0.2565, 0.2761)

    HDF5 File Structure:
        - train_images
            - image_0, image_1, ..., image_n
            - label_0, label_1, ..., label_n
        - test_images
            - image_0, image_1, ..., image_n
            - label_0, label_1, ..., label_n

    Note:
        The function only saves the dataset to HDF5 if the 'cifar100' file does not already exist.
    """
    
    
    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))])
    
    trainset = torchvision.datasets.CIFAR100(root='./data', train=True,
                                        download=True, transform=transform)
    testset = torchvision.datasets.CIFAR100(root='.data', train=False,
                                        download=True, transform=transform)
      
    if not os.path.exists("cifar100"):  
        
        with h5py.File("cifar100", 'w') as f:
            
            train_images = f.create_group('train_images')
            test_images = f.create_group('test_images')
            
            for idx, (image, label) in enumerate(trainset):
                train_images.create_dataset(f"image_{idx}", data=image.numpy())
                train_images.create_dataset(f"label_{idx}", data=label)
            
            for idx, (image, label) in enumerate(testset):
                test_images.create_dataset(f"image_{idx}", data=image.numpy())
                test_images.create_dataset(f"label_{idx}", data=label)  
                
                
         
def getTrainData():
    """
    Retrieves the training data from the HDF5 file 'cifar100'.

    This function opens the HDF5 file 'cifar100' in read mode and extracts the training images and labels.
    The data is stored in numpy arrays and returned to the caller.

    Returns:
        tuple: A tuple containing two numpy arrays:
            - train_images (numpy.ndarray): Array of training images.
            - train_labels (numpy.ndarray): Array of training labels.
    """
    with h5py.File("cifar100", 'r') as f:
        
        train_images = np.array([f['train_images'][key][()] for key in f['train_images'].keys()])
        train_labels = np.array([f['train_labels'][key][()] for key in f['train_labels'].keys()])
        
        return train_images, train_labels   
        
def getTestData():
    """
    Retrieves the test data from the HDF5 file 'cifar100'.

    This function opens the HDF5 file 'cifar100' in read mode and extracts the test images and labels.
    The data is stored in numpy arrays and returned to the caller.

    Returns:
        tuple: A tuple containing two numpy arrays:
            - test_images (numpy.ndarray): Array of test images.
            - test_labels (numpy.ndarray): Array of test labels.
    """
    
    with h5py.File("cifar100", 'r') as f:
        
        test_images = np.array([f['test_images'][key][()] for key in f['test_images'].keys()])
        test_labels = np.array([f['test_labels'][key][()] for key in f['test_labels'].keys()])
        
        return test_images, test_labels
    
    

if __name__ == "__main__":
    loadCIFAR100()
    train_images, train_labels = getTrainData()
    test_images, test_labels = getTestData()
    
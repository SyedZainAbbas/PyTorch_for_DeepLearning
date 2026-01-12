# PyTorch for Deep Learning

## Introduction

This repository serves as a comprehensive tutorial for learning PyTorch and its applications in deep learning. It contains a collection of Jupyter notebooks that progressively introduce fundamental concepts and practical implementations, designed for anyone seeking to develop a solid understanding of PyTorch's core mechanisms.

## Fundamentals of PyTorch

Before diving into building neural networks, it is essential to understand the foundational building blocks that PyTorch provides. The framework is built around the concept of **tensors**, which are the primary data structures used for all computations.

### Tensors: The Foundation

A tensor is essentially a multi-dimensional array of numerical values. It can be one-dimensional (a vector), two-dimensional (a matrix), three-dimensional, or of even higher dimensions. PyTorch tensors are optimized for both CPU and GPU computations, making them ideal for large-scale numerical operations required in deep learning.

Tensors can be created in several ways: directly from data using `torch.tensor()`, by specifying a desired shape with functions like `torch.ones()`, `torch.zeros()`, or `torch.randn()`, or by replicating the structure of an existing tensor using functions like `torch.randn_like()`.

Three key attributes define a tensor:

- **Shape**: The dimensions of the tensor (e.g., a tensor of shape (2, 3) has 2 rows and 3 columns)
- **Data Type (dtype)**: The type of values stored in the tensor (default is `float32` for model parameters)
- **Device**: The hardware on which the tensor resides—either CPU or GPU (CUDA)

### Automatic Differentiation (Autograd)

One of PyTorch's most powerful features is its automatic differentiation system, accessible through the `requires_grad` parameter. By setting `requires_grad=True` on a tensor, PyTorch begins tracking all operations performed on that tensor. This tracking creates a computational graph, which enables PyTorch to compute gradients automatically via backpropagation—a fundamental algorithm for training neural networks.

### Computational Graphs

As operations are performed on tensors with `requires_grad=True`, PyTorch constructs a dynamic computational graph. Each operation becomes a node in this graph, and the relationships between tensors are represented as edges. When backpropagation is initiated, PyTorch traverses this graph in reverse, using the chain rule to compute gradients efficiently.

![Computational Graph Example](comp_graph.png)

### Tensor Operations

PyTorch supports a rich set of operations for manipulating tensors:

- **Element-wise multiplication** (`*`): Multiplies corresponding elements of two tensors
- **Matrix multiplication** (`@`): Performs standard matrix multiplication
- **Reductions**: Operations like `sum()`, `mean()`, and `max()` that aggregate values along specified dimensions. When `dim=0`, aggregation occurs along rows; when `dim=1`, aggregation occurs along columns.

### Indexing and Selection

PyTorch provides flexible mechanisms for accessing tensor elements:

- **Basic indexing**: Using standard array notation to extract rows, columns, or sub-tensors
- **Dynamic selection**: Functions like `torch.argmax()` to find indices of maximum values along a dimension
- **Gather operations**: `torch.gather()` for custom element selection based on specified indices

---

## The 5-Step Deep Learning Training Loop

At the heart of training neural networks lies a fundamental iterative process. Understanding this loop is crucial for grasping how machine learning models learn from data. The following section introduces this concept at a high level; for detailed implementations and hands-on examples, please refer to the `torch_fundamentals.ipynb` notebook.

### Overview of the Training Loop

The training process consists of five essential steps that are repeated iteratively:

1. **Forward Pass**: Make a prediction using current parameters
2. **Loss Calculation**: Quantify the error between prediction and ground truth
3. **Backward Pass (Gradient Computation)**: Calculate gradients of the loss with respect to parameters
4. **Parameter Update**: Adjust parameters in the direction that reduces loss (gradient descent)
5. **Gradient Reset**: Clear accumulated gradients for the next iteration

![The 5-Step Deep Learning Recipe](pytorch_5_steps.png)

This systematic approach ensures that models gradually improve their predictions over multiple training iterations, ultimately learning to capture patterns in the data.

---

## Notebook Structure

### 01_training_loop_from_scratch.ipynb

This notebook implements the 5-step training loop from scratch using raw tensor operations. It provides an intuitive understanding of how neural network training works at the fundamental level, without relying on high-level abstractions. By working directly with tensors and gradients, you will develop a deeper appreciation for the mechanisms underlying deep learning.

The notebook uses a simple linear regression task as a pedagogical example—fitting a linear function to synthetic data with noise. This simplicity allows you to focus on understanding the training loop itself, rather than grappling with model complexity.

*This implementation is based on the PyTorch tutorial available [here](https://www.youtube.com/watch?v=GaLL7ZeXsWk).*

### 02_training_with_pytorch_modules.ipynb

This notebook shows how PyTorch modules streamline the same 5-step training loop. It introduces `nn.Module` and `nn.Linear`, demonstrates activations (ReLU), normalization and dropout layers, and pairs a loss function with `torch.optim` to condense forward, backward, and parameter updates into a few clear lines. It is a light follow-along of the [PyTorch tutorial](https://www.youtube.com/watch?v=GaLL7ZeXsWk) and builds directly on the concepts from the first notebook.

### 03_fully_connected_network.ipynb

This notebook demonstrates building a fully connected neural network on real-world tabular data. We use NYC taxi fare prediction as a practical case study, combining categorical and continuous features through embeddings—a technique that learns meaningful vector representations of categorical values.

**Key topics covered:**
- **Feature engineering**: Extracting meaningful features from raw data (distance from GPS coordinates, time-based features)
- **Outlier handling**: Data-driven trimming to remove extreme values and stabilize training
- **Embeddings**: Transforming categorical features into learned vector representations
- **Network architecture**: Multi-layer networks with batch normalization and dropout for regularization
- **Early stopping**: Monitoring convergence to prevent unnecessary computation

The notebook demonstrates training on the full dataset and provides evaluation metrics and visualizations. It sets the stage for mini-batch training with DataLoaders in the next notebook.

### 04_convolutional_neural_networks.ipynb

This notebook introduces convolutional neural networks (CNNs) and demonstrates their advantages over fully connected networks (FCNs/ANNs) for image classification, using the MNIST handwritten digit dataset as a case study.

**Key topics covered:**
- **CNN architecture:** Building a simple CNN with convolutional, pooling, and fully connected layers in PyTorch
- **Parameter efficiency:** How CNNs use local filters and weight sharing to drastically reduce the number of trainable parameters compared to FCNs
- **Spatial feature extraction:** Leveraging the 2D structure of images to learn hierarchical features (edges, shapes, digits)
- **Training and evaluation:** Training both an FCN and a CNN on MNIST, plotting loss and accuracy, and comparing their performance
- **Practical comparison:** Side-by-side analysis of parameter counts and final test accuracy for FCN vs CNN

The notebook walks through the full workflow: data loading, model definition, training loops, and final evaluation. It highlights why CNNs are the preferred choice for image tasks—achieving higher accuracy with fewer parameters and better generalization. The summary at the end distills the main lessons and practical advice for choosing architectures in computer vision projects.
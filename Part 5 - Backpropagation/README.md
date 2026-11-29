> [!WARNING]
> 🚧 **Work in Progress**
>
> Part 5 written is still in progress , video is finished. Written github readme blog post will be finished soon

# Part 5 - Backpropagation

Last time we finished the feedforward code it now supports multiple inputs, and the neural network can have multiple layers. Now we will implement backpropagation so we can get the gradients and finally do gradient descent.

## 1. Motivation

After we feedforward our input through the network we get some output activations.
This output activations however are rather random since our neural network isn’t trained yet.
So we need to train it.  For training we can use gradient descent. 
But in order to use gradient descent we need to compute the gradients first. And the way compute the gradients is through backpropagation.

## 2. Backpropagation Math

### 2.1 Initial Gradients

**Single Neuron**

We start by looking at the last layer first and then how to move backwards through the network. So first we need an initial gradient for the output neuron usually this comes from a loss function.
For starters we are just going to assume that the gradients of the output neurons can be described as “target – activations”. Where target is the value, we want our neural network to produce. 
For example if let’s say we want our neuron to produce the value 0.8 but it actually produces 0.67.
Then target – activations will be 0.13 . So the gradient for this neuron would be 0.13

<img width="940" height="203" alt="image" src="https://github.com/user-attachments/assets/2f5f3668-b788-429a-84cd-a6a0d97486ed" />

Each target has its corresponding input.
In the current image we can see only one output neuron.

**Multiple Neurons**

Each neuron has its own target and it’s own activation.
We compute all the gradients for all the biases.
For every neuron we use it's desired target and it’s current activation value.

<img width="1102" height="462" alt="vid (3)" src="https://github.com/user-attachments/assets/77fedfe5-f3ac-467d-9d87-d20b94c77ac4" />

**Multiple Input Target Pairs**

Additionally, we need to do this for every input to be more precise for every input target pair (dapoint int the training data). 
Now it looks like a matrix. From left to right we go from input 1 to input 3 from top to bottom we go from neuron 1 to neuron 3.

<img width="2112" height="513" alt="vid (4)" src="https://github.com/user-attachments/assets/7fbe4b9b-76e6-4048-ab49-c436cb221986" />

### 2.2 Gradients of Weights
Now that we have our initial gradients we can compute the gradients of the weights. Every weight connects one neuron from the previous layer to a neuron of the current layer so in this example the gradient of the weight w11 can be computed by multipleying activation value of neuron 1 in the previous layer with the gradient of the bias of neuron 1 in the current layer.

<img width="1263" height="661" alt="vid (5)" src="https://github.com/user-attachments/assets/71740522-2384-4205-b079-2884cfdd76b3" />


The gradient for the next weight (w_21) can be computed by multiplying activation of neuron 1 in the previous layer with the gradient of the bias of neuron 2 in the current layer. 

<img width="1151" height="662" alt="vid (6)" src="https://github.com/user-attachments/assets/9781b015-4d9c-4a2b-bbb3-2365f6a74e96" />

Gradient of w_31 can be computed by activation of neuron 1 in the previous layer times the gradient of the bias of neuron 3  in the current layer. 

<img width="1151" height="661" alt="vid" src="https://github.com/user-attachments/assets/713be12b-79ef-479a-afc1-719ea18aef03" />
<img width="915" height="128" alt="bpfc00" src="https://github.com/user-attachments/assets/fa26ee33-e875-49b5-b251-75828a20b274" />

**Summary**

The gradient of the weight can be computed by activation value of its neuron in the previous layer times the gradient of the bias of its other neuron in the current layer. 

<img width="500" alt="high_res_grad_weight" src="https://github.com/user-attachments/assets/05066db8-b767-4b14-88e7-3720cc80b9f8" />


Allright so we had a look at how to compute the gradient for a few selected weights but remember we pass multiple inputs through the neural network at once so every weight therefore has one gradient with respect to one input.


<img width="1338" height="201" alt="muli_g_w" src="https://github.com/user-attachments/assets/25d34759-a6ba-4087-b951-17d6a7232ccf" />

### 2.3 Going Backwards

Now I will explain how we can go backwards. We want to answer the question what influence do the neurons of the previous layer have. For the first neuron in the layer before I marked all the paths it influences the output layer. Which is through all the outgoing weights. 

<img width="826" height="792" alt="bp2_2" src="https://github.com/user-attachments/assets/fda3cc1c-33ae-4fd6-b6be-2bc51c2ac875" />


To compute the gradient of this neuron we multiply the gradient of the output neuron with the value of the weight. 
But we have multiple paths. So we need to sum them up so the full equation here is:

<img width="915" height="128" alt="bpfc00" src="https://github.com/user-attachments/assets/34e15b3b-9d49-4f59-9802-c736c940ce83" />


This gives us the gradient with respect to the activation of this neuron.

However what we really care is not the gradient of the activation but the gradient of the bias (since that's a learnable parameter). 
So we need to think how the bias and the activation is related.
The bias and the activation relate in the following way:  **activation = sigmoid(w*x + b)** 


So we also need to include the derivative of the sigmoid function in order to get the correct gradient of the weight.
<img width="1199" height="191" alt="bpfc0" src="https://github.com/user-attachments/assets/95c0cfd4-b88f-4914-a4a7-9af9273f86e2" />
which solves to:
<img width="1364" height="140" alt="bpfc1" src="https://github.com/user-attachments/assets/df6a0100-35b0-46e1-86df-8563d0c9057e" />

### 2.4 Summary

Ok to summarize the gradient computation can be split into the following parts:

1.	Compute gradients of the output neurons (defined by loss function) for every input individually
2.	Compute gradients of weights once you have gradients of bias for each input individually
3.	Compute gradients of bias of previous layer

Alright now we have all the ingredients to implement the full algorithm. We just need to apply step 2 and step 3 in a loop until we reach the beginning of the neural network.


## 3. Backpropagation Parallelization Strategy

Now that we know what needs to be done. We can think about how to parallelize our task. The most important and most obvious parallelization is to leverage that each input can be processed independently from all the other inputs. So this is very good and easy to parallelize . I will introduce you now to the concept of **CUDA Grids** . 

Until now we only used a **single thread Block** The issue with Thread Blocks is that they are usually limited to 1024 threads. 

<img width="1178" height="591" alt="grafik" src="https://github.com/user-attachments/assets/135af33f-7d97-479e-9a45-c46ba25ceb27" />


But 1024 threads is not really enough for us. Since our current implementation uses 1 thread per neuron and one for each input the maximum we would be able to have is a neural network with 36 neurons per layer and 36 batch size. (Cause 36*36 is 1024)
In CUDA you can launch multiple of these blocks through which is called a **Grid** (CUDA Grid)

<img width="621" height="447" alt="CUDA Grid" src="https://github.com/user-attachments/assets/88372e48-d5cb-473c-9b75-d4b855e20cd7" />


Here is a depiction of how we will utilize this grid for our problem. Every Thread inside a Block takes care of one neuron and every block inside the grid takes care of one input of the batch.

<img width="1636" height="250" alt="cuda_grid_dimensions" src="https://github.com/user-attachments/assets/4d1fe820-029c-45b8-94e2-5e8494d96c97" />

### 3.1 Grids vs Blocks

The main difference is before we only used a single block now we will use multiple blocks.
The second difference is the logical distribution of threads. Before we had a 2 dimensional array of threads where the position of a thread, along the x axis was the neuron index in a layer.
And the position of a thread along the y axis was the  input index.

<img width="2370" height="711" alt="grid_before_after" src="https://github.com/user-attachments/assets/43001434-9ffc-4912-8847-2b1dae626b94" />

The reason why the new approach is better is because the hardware and programming model was designed in that way to have blocks compute independent work and threads inside a block to cooperate.  Additionally, there is no limit on how many blocks can be launched inside 

Here is a quote from the official CUDA Documentation

<img width="1491" height="866" alt="grafik" src="https://github.com/user-attachments/assets/<img width="2905" height="1383" alt="gradients_datastructure_biases" src="https://github.com/user-attachments/assets/440c22ad-5ad3-471b-a7b2-ffa92fc3e0d7" />
e3ac5069-bac2-450d-b1f4-c083ba73d9e4" />

## 4. Datastructures

Let's talk about new datastructures. Most of the datastructures we already have but we need  2 new Datastructures.

1. Datastructure for the Gradients of the biases
2. Datastructures for the Gradients of the weights
## 4.1 Gradients for Biases

<img width="2905" height="1383" alt="gradients_datastructure_biases" src="https://github.com/user-attachments/assets/92ae4d46-a7eb-413d-bf74-8aed9136cf25" />



First we make sure we can store all the gradients for the biases. Look at the following network we have 1 input layer and 2 hidden layers and one output layer. In this example we therefore have 6 biases in the first hidden layer 4 biases in the 2nd hidden layer and 1 bias in the output layer. Totalling 11 biases. However we also have multiple inputs therefore we need to multiply this total number of biases with the batch size. In the current image I used 2 inputs so totalling up to 22 floating point numbers we have to store.

## 4.2 Gradients for the Weights

<img width="4684" height="2625" alt="gradients_datastructure_weights" src="https://github.com/user-attachments/assets/5d3a9f4e-05f7-4e27-a1c7-9ecca1bcb32d" />


Now let’s take care of the weights we , same network here between the input layer and first hidden layer we have 48 weights because 8 * 6 is 48 . Between the first hidden layer and the second hidden layer we have 24 weights because 6 * 4  is 24. And between the 2nd hidden layer and the output layer we have 4 weights because of 4 * 1 is 4 . Totalling up to 76 weights. But again since we have one gradient per weight for every input we need to multiply this number by the batch size in the current image we use 2 inputs so totalling up to 152 floating point number we need to store.

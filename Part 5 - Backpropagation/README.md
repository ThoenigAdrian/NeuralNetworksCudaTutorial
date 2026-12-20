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

<img width="1491" height="866" alt="grafik" src="https://github.com/user-attachments/assets/e3ac5069-bac2-450d-b1f4-c083ba73d9e4" />

## 4. Datastructures

Let's talk about new datastructures. Most of the datastructures we already have but we need  2 new Datastructures.

1. Datastructure for the Gradients of the biases
2. Datastructures for the Gradients of the weights
## 4.1 Gradients for Biases

<img width="2905" height="1383" alt="gradients_datastructure_biases" src="https://github.com/user-attachments/assets/92ae4d46-a7eb-413d-bf74-8aed9136cf25" />



First we make sure we can store all the gradients for the biases. Look at the following network we have 1 input layer and 2 hidden layers and one output layer. In this example we therefore have 6 biases in the first hidden layer 4 biases in the 2nd hidden layer and 1 bias in the output layer. Totalling 11 biases. However we also have multiple inputs therefore we need to multiply this total number of biases with the batch size. In the current image I used 2 inputs so totalling up to 22 floating point numbers we have to store.

## 4.2 Gradients for the Weights

<img width="4684" height="2625" alt="gradients_datastructure_weights" src="https://github.com/user-attachments/assets/5d3a9f4e-05f7-4e27-a1c7-9ecca1bcb32d" />


Now let’s take care of the weights between the input layer and first hidden layer we have 48 weights because 8 * 6 is 48 . Between the first hidden layer and the second hidden layer we have 24 weights because 6 * 4  is 24. And between the 2nd hidden layer and the output layer we have 4 weights because of 4 * 1 is 4. Totalling up to 76 weights. But again since we have one gradient per weight for every input we need to multiply this number by the batch size in the current image we use 2 inputs so totalling up to 152 floating point number we need to store. This concludes the 2 new data structures we need.

## 5 Code

Let’s change the code and add the new memory regions for the gradients. 

### 5.1 Kernel definition
First we change the kernel name to feed_forward_and_backprop.
`kernel.cu` · line 17

```diff
-__global__ void multiple_inputs(float *weight_matrix, float *biases, float *z_values, float *activation_values, int* shape, int shape_length)
+__global__ void feed_forward_and_backprop(float *weight_matrix, float *biases, float *z_values, float *activation_values, int* shape, int shape_length)
 {
 	int id = threadIdx.x;

 	// Define offset for the current layer
 	int layer_offset_z = 0;
```

Next we add the parameters for the gradients of the biases and weights to the kernel.

`kernel.cu` · line 17

```diff
-__global__ void feed_forward_and_backprop(float *weight_matrix, float *biases, float *z_values, float *activation_values, int* shape, int shape_length)
+__global__ void feed_forward_and_backprop(float *weight_matrix, float *biases, float *z_values, float *activation_values, int* shape, int shape_length, float *gradients, float *gradients_weights)
 {
 	int id = threadIdx.x;
```

### 5.2 Memory Allocation
Next we add in all the code so we can allocate the memory for the gradients in the main function.

This includes:
1.	Getting the host memory
2.	Initializing the gradients to 0.0f
3.	Defining pointers to device memory
4.	Computing the number of bytes we need
5.	Allocating the device memory via cudaMalloc
6.	And initializing the device memory with all 0.0s by copying the values of the host.


**Getting the host memory**

`kernel.cu` · line 98

```diff
 	// Initialize z Matrix
 	int nr_z = nr_biases * NR_INPUTS;
 	float *host_z = new float [nr_z] {0.0f};
+	float *host_gradients = new float[nr_biases * NR_INPUTS];
+	float *host_gradients_weights = new float[nr_weights * NR_INPUTS];
```

**Initializing the gradients to 0.0f**

`kernel.cu` · line 98

```diff
 	// Initialize z Matrix
 	int nr_z = nr_biases * NR_INPUTS;
 	float *host_z = new float [nr_z] {0.0f};
-	float *host_gradients = new float[nr_biases * NR_INPUTS];
-	float *host_gradients_weights = new float[nr_weights * NR_INPUTS];
+	float *host_gradients = new float[nr_biases * NR_INPUTS] {0.0f};
+	float *host_gradients_weights = new float[nr_weights * NR_INPUTS] {0.0f};
```

**Defining pointers to device memory**

`kernel.cu` · line 110

```diff
 	// Allocate GPU device memory
 	float *d_biases, *d_weights, *d_activations, *d_z;
+	float *d_gradients, *d_gradients_weights;
 	int *d_shape;
 	cudaMalloc(&d_biases, bytes_biases);
 	cudaMalloc(&d_weights, bytes_weights);
```

**Computing the number of bytes**

 Which for the weights can be computed via: `nr_weights * nr_inputs * sizeof(float)`
 
 and for the biases: `nr_biases * nr_inputs * sizeof(float)`

`kernel.cu` · line 106

```diff
 	const size_t bytes_biases = nr_biases * sizeof(float);
 	const size_t bytes_z = nr_z * sizeof(float);
 	const size_t bytes_weights = nr_weights * sizeof(float);
 	const size_t bytes_activations = nr_activations * sizeof(float);
 	const size_t bytes_shape = sizeof(int) * shape_length;
+	const size_t bytes_gradients = sizeof(float) * nr_biases * NR_INPUTS;
+	const size_t bytes_gradients_weights = sizeof(float) * nr_weights * NR_INPUTS;
```

**Allocating the device memory via cudaMalloc**

`kernel.cu` · line 116

```diff
 	cudaMalloc(&d_biases, bytes_biases);
 	cudaMalloc(&d_weights, bytes_weights);
 	cudaMalloc(&d_activations, bytes_activations);
 	cudaMalloc(&d_z, bytes_z);
 	cudaMalloc(&d_shape, bytes_shape);
+	cudaMalloc(&d_gradients, bytes_gradients);
+	cudaMalloc(&d_gradients_weights, bytes_gradients_weights);

 	// Copy data from CPU Memory to GPU Memory
```

**And initializing the device memory with all 0.0s**

We can initialize the device memory to all 0 via copying the contents of the host since we already set that to 0.

`kernel.cu` · line 123

```diff
 	// Copy data from CPU Memory to GPU Memory
 	cudaMemcpy(d_biases, host_biases, bytes_biases, cudaMemcpyHostToDevice);
 	cudaMemcpy(d_weights, host_weights, bytes_weights, cudaMemcpyHostToDevice);
 	cudaMemcpy(d_activations, host_activations, bytes_activations, cudaMemcpyHostToDevice);
 	cudaMemcpy(d_z, host_z, bytes_z, cudaMemcpyHostToDevice);
 	cudaMemcpy(d_shape, shape, bytes_shape, cudaMemcpyHostToDevice);
+	cudaMemcpy(d_gradients, host_gradients, bytes_gradients, cudaMemcpyHostToDevice);
+	cudaMemcpy(d_gradients_weights, host_gradients_weights, bytes_gradients_weights, cudaMemcpyHostToDevice);

 	// Call cuda kernel
```



**Copy the gradients back after the kernel finishes**

Ok and one final thing regarding our new gradient memory we need to do before we forget is to tranfer the values back after the kernel call and free the memory.

`kernel.cu` · line 132

```diff
 	// After we caclulated the activations and z values we need to copy the data from GPU Memory back to the CPU Memory
 	cudaMemcpy(host_activations, d_activations, bytes_activations, cudaMemcpyDeviceToHost);
 	cudaMemcpy(host_z, d_z, bytes_z, cudaMemcpyDeviceToHost);
+	cudaMemcpy(host_gradients, d_gradients, bytes_gradients, cudaMemcpyDeviceToHost);
+	cudaMemcpy(host_gradients_weights, d_gradients_weights, bytes_gradients_weights, cudaMemcpyDeviceToHost);

 	// Free our memory
```


Now that we have prepared all this memory for the gradients, the only thing left, is to pass them to the CUDA Kernel call.

**Free the device buffers after the copy**

`kernel.cu` · line 139

```diff
 	// Free our memory
 	cudaFree(d_biases);
 	cudaFree(d_weights);
 	cudaFree(d_activations);
 	cudaFree(d_z);
 	cudaFree(d_shape);
+	cudaFree(d_gradients);
+	cudaFree(d_gradients_weights);

 	int z_offset = 0;
```


### 5.3 Kernel Call

Now that we have prepared all this memory for the gradients, the only thing left, is to pass them to the CUDA Kernel call.
And while we are already at the topic of calling the kernel before we discussed that we are going to change the Parallelization Strategy to have 1 Block per Input and one thread per neuron in each block. Before we had a two dimensional block where on the y dimension we had the inputs and on the x dimension we had the neurons. Now we just use 1 dimensional block and a one dimension grid The size of the grid is measured in blocks and is therefore equal to the batch size.  
<img width="2370" height="711" alt="grid_before_after" src="https://github.com/user-attachments/assets/347b1f5c-badf-4aff-aad6-ec9433535ce8" />

The thread block dimensions got simpler since now we only use 1 active dimension which is the x dimension and which is equal to the number of neurons the largest layer has.

`kernel.cu` · line 127

```diff
 	// Call cuda kernel
 	int nr_threads_x_dimension = *std::max_element(shape + 1, shape + shape_length);
-	dim3 thread_block_dimensions(nr_threads_x_dimension, NR_INPUTS);
+	dim3 thread_block_dimensions(nr_threads_x_dimension);
 	dim3 grid_dimensions(NR_INPUTS);
 	feed_forward_and_backprop << <grid_dimensions, thread_block_dimensions >> > (d_weights, d_biases, d_z, d_activations, d_shape, shape_length, d_gradients, d_gradients_weights);
```
### 5.4 Kernel Changes

#### 5.4.1 Initial Gradients
So now we start with the gradient of the output neurons. As we discussed before in the theoretical math section . We can assume that the gradients of the output neurons are activation – target value.
Where target value comes from our training data basically. It’s just what the output of the neuron should be. 

So basically we just do: gradient = activation – target
<img width="1000"  alt="b1codesyntaxhighlighting" src="https://github.com/user-attachments/assets/359c1c7f-e519-404c-92a1-66d2f9099574" />
Let’s explain how the indexing works. 
We have the gradients_offset_table which points us into the beginning of the memory region for the for the given layer. Insert Image .

The second part of the indexing equation `blockIdx.x*output_neurons` points us into the beginning of the memory region for the given INPUT. Remember the blockIdx.x variable is basically our input number.
And the `threadIdx.x is` for the neuron nr. 

The indexing for the target values works the same way but since we don’t have layers here we just drop the first term of the indexing equation which is the offset_table. 
<img width="963" height="302" alt="target_datastructure drawio" src="https://github.com/user-attachments/assets/510e7efd-ea9c-4acd-b731-c6bd390eec9d" />

#### 5.4.2 Going Backwards - Computing Gradients for all Layers

The next part is the backpropagating through all the layers so we can obtain the gradients for all the biases of the previous layers.
So now we iterate through all the layers starting with the second last. 

```diff
+	for (int layer = shape_length - 2; layer > 0; layer--)
+	{
+		// BP 2 + 3
+		if (threadIdx.x < shape[layer])
+		{
+            float grad = 0.0f;
+			int c = gradients_offset_table[layer - 1] + blockIdx.x * shape[layer] + threadIdx.x;;
+			for (int higher_layer_neuron_nr = 0; higher_layer_neuron_nr < shape[layer+1]; higher_layer_neuron_nr++)
+			{
+				int a = gradients_offset_table[layer] + higher_layer_neuron_nr + blockIdx.x * shape[layer + 1];
+				int b = wm_offset_table[layer] + higher_layer_neuron_nr * shape[layer] + threadIdx.x;
+				grad += gradients[a] * weight_matrix[b];
+			}
+            float activation = activation_values[activation_offset_table[layer] + threadIdx.x + blockIdx.x * shape[layer]];
+			float sig_strich = activation * (1 - activation);
+			gradients[c] = grad * sig_strich;
+		}
+		__syncthreads();
+	}
```

We have the if statement to make sure only threads which have an associated neuron execute code. We initialize a local gradient variable to zero. And then we add up all the gradients multiplied by their respective weight of the next layer. 
<img width="826" height="792" alt="bp2_2" src="https://github.com/user-attachments/assets/eb0e820a-937f-4798-afd0-a92d65a06608" />


Then we compute the gradient of the activation function which for sigmoid is `activation * 1 – activation`  and move the freshly computed gradient into global memory . After backpropgating through one layer we need to `__synchtreads()` to make sure all the gradients have been calculated before we move one layer back. 

```cpp
{
    ....
    float activation = activation_values[activation_offset_table[layer] + threadIdx.x + blockIdx.x * shape[layer]];
    float sig_strich = activation * (1 - activation);
    gradients[c] = grad * sig_strich;
}
__syncthreads();
```

#### 5.4.3 Gradients for the weights  

Alright next we need to compute the gradients for the weights. It’s very easy to compute it’s just activation of the incoming neuron of the weight times the gradient of the output neuron the weight is connected to.

<img width="1263" height="661" alt="vid (5)" src="https://github.com/user-attachments/assets/df8efc7e-90b5-4043-b354-ee9939dc42af" />

```cpp
	// BP4 
	for (int layer = 0; layer < shape_length - 1; layer++)
	{
		int nr_weights = shape[layer] * shape[layer + 1];
		// for each weight one thread
		if (threadIdx.x < nr_weights)
		{			
			gradients_weights[wm_offset_table[layer] * gridDim.x + blockIdx.x * nr_weights + threadIdx.x] = 
				activation_values[activation_offset_table[layer] + blockIdx.x * shape[layer] + threadIdx.x % shape[layer]] * 
				gradients[gradients_offset_table[layer] + blockIdx.x * shape[layer + 1] + threadIdx.x / shape[layer]];
		}
	}
```

The indexing works the following way: We have the weight matrix offset table which points us into the correct layer. 

<img width="1747" height="780" alt="grafik" src="https://github.com/user-attachments/assets/d9f1b58f-34fc-4dc1-ad09-ade56041b94f" />


The weight matrix offset table alone does NOT give us the correct index for the array where we store the gradients of the weights since we store multiple gradients for all the weights. This is because we have multiple inputs, therefore we need to multiply it with gridDim.x  Which corresponds to the number of inputs. 
The second term is blockIdx.x * nr_weights which moves us to the correct input. Nr_weights corresponds to the number of weights in the current layer.
<img width="4684" height="2625" alt="grafik" src="https://github.com/user-attachments/assets/627e2b5e-6484-48b8-bed5-fa8f6e0bcb30" />
And finally we index by threadIdx.x to give each thread one weight.

The way we can use threadIdx.x to automatically read the correct activation and gradient is a bit tricky.
In order to get the correct activation value we use a offset table , then we index by input via `blockIdx.x * shape[layer]`  and then we do a module operation on the `threadIdx.x` by the `shape[layer]`.
The indexing for the gradients of the bias works in the same fashion. First layer offset , then input offset but this time we use the neuron count of the next layer. And then we devide the threadIdx.x by the shape of the previous layer.

Since this can be a bit hard to visualize I made an overview:

Let’s assume we have a 4 by 3 layer. 4 input neuron and 3 output neurons.

<img width="3000" height="1380" alt="bp4-index-0" src="https://github.com/user-attachments/assets/449b129d-8504-4227-8023-19e2f9166f10" />


And now for each thread we will compute the Activation index and gradient bias index.


| Gradient_weight_index = `threadIdx.x` | Activation index = `threadIdx.x%shape[layer]` | Gradient Bias Index = `threadIdx.x/shape[layer]` |
| ---: | ---: | ---: |
| 0 <img width="3000" height="1380" alt="bp4-index-0" src="https://github.com/user-attachments/assets/6c89f09f-53a9-4c5a-8cd7-43306e886134" /> | 0 | 0 |

| 1 <img width="3000" height="1380" alt="bp4-index-1" src="https://github.com/user-attachments/assets/0b931acf-bfeb-4c62-aa85-8f0211d7455a" /> | 1 | 0 |
| 2 <img width="3000" height="1380" alt="bp4-index-2" src="https://github.com/user-attachments/assets/1e9fc53a-aaf3-4d68-8b6e-c14915f80a94" /> | 2 | 0 |
| 3 <img width="3000" height="1380" alt="bp4-index-3" src="https://github.com/user-attachments/assets/657e856c-19c5-4aba-8a06-b4679d3eaa49" /> | 3 | 0 |
| 4 <img width="3000" height="1380" alt="bp4-index-4" src="https://github.com/user-attachments/assets/695f5d46-6676-43a3-a7eb-a3a5c1639467" /> | 0 | 1 |
| 5 <img width="3000" height="1380" alt="bp4-index-5" src="https://github.com/user-attachments/assets/fed44308-7ae0-45c7-8b9f-45af83f62f87" /> | 1 | 1 |
| 6 <img width="3000" height="1380" alt="bp4-index-6" src="https://github.com/user-attachments/assets/262cd710-6f06-4ec4-9266-6367448418b9" /> | 2 | 1 |
| 7 <img width="3000" height="1380" alt="bp4-index-7" src="https://github.com/user-attachments/assets/6a039d1b-11a6-4bce-8652-f749e13c909e" /> | 3 | 1 |
| 8 <img width="3000" height="1380" alt="bp4-index-8" src="https://github.com/user-attachments/assets/6187498e-4d15-4827-ba91-7f159cc57309" /> | 0 | 2 |
| 9 <img width="3000" height="1380" alt="bp4-index-9" src="https://github.com/user-attachments/assets/1bd6f534-fab6-4da1-8869-d8b56949f81f" /> | 1 | 2 |
| 10 <img width="3000" height="1380" alt="bp4-index-10" src="https://github.com/user-attachments/assets/75a4a101-4126-4150-8c8c-ea5fe4f732b3" /> | 2 | 2 |
| 11 <img width="3000" height="1380" alt="bp4-index-11" src="https://github.com/user-attachments/assets/5d8a8665-8572-41cf-a78c-716a6bea4fd5" /> | 3 | 2 |

Alright let’s finish the rest of the table.
Now let’s look if that makes sense. Our memory layout is structured in the following hierarchy.
Biggest Chunk are layers, Then the next biggest chunk are inputs. And finally individual neurons.

So now let’s go through the table and visualize every memory access. And also, color it in the network. I will use color green for the bias gradient, red for the weight gradient and blue for the activation of the neuron.
[show indexing again]


## 5.8 Summary 

Let’s summarize what we did: We implemented the backpropagation algorithm. We started with the gradients of the output layer, then went backwards layer by layer for all the biases. After that we computed the gradients for all the weights. Now we have gradients for every input target pair. With these gradients, we can do gradient descent which we will cover in the next video.

<img width="1050" height="851" alt="grad_desc" src="https://github.com/user-attachments/assets/85c08ca2-99e1-4f53-822e-53f14b3aa087" />


`kernel.cu` · line 26

```diff

 	// Define offset for the current layer
 	int layer_offset_z = 0;
 	int layer_offset_b = 0;
 	int layer_offset_weights = 0;
 	int layer_offset_activations_input_layer = 0;
-	int layer_offset_activations_current_layer = shape[0] * blockDim.y;
+	int layer_offset_activations_current_layer = shape[0] * gridDim.x;
```

### Stop the forward loop at the last layer transition

`kernel.cu` · line 28

```diff
-	for (int shape_index = 0; shape_index < shape_length; shape_index++)
+	for (int shape_index = 0; shape_index < shape_length - 1; shape_index++)
 	{
 		// Other threads don't execute anything to avoid out of bounds access
 		if (id < shape[shape_index + 1])
 		{
 			int nr_inputs_to_this_layer = shape[shape_index];
 			int layer_size = shape[shape_index + 1];
```

### Use the block index to read the input and write its result

`kernel.cu` · lines 39–48

```diff
 			// w*x
 			for (int neuron_nr = 0; neuron_nr < nr_inputs_to_this_layer; neuron_nr++)
 			{
-				z_values[layer_offset_z + threadIdx.y * layer_size + id] += weight_matrix[layer_offset_weights + (nr_inputs_to_this_layer)* id + neuron_nr] *
-					activation_values[layer_offset_activations_input_layer + threadIdx.y * nr_inputs_to_this_layer + neuron_nr];
+				z_values[layer_offset_z + blockIdx.x * layer_size + id] += weight_matrix[layer_offset_weights + (nr_inputs_to_this_layer)* id + neuron_nr] *
+					activation_values[layer_offset_activations_input_layer + blockIdx.x * nr_inputs_to_this_layer + neuron_nr];
 			}

 			// w*x + b
-			z_values[layer_offset_z + threadIdx.y * layer_size + id] += biases[layer_offset_b + id];
+			z_values[layer_offset_z + blockIdx.x * layer_size + id] += biases[layer_offset_b + id];

 			// sig(w*x + b)
 			// + shape[shape_index] => write activation values for next layer,instead of overwriting the input values
-			activation_values[layer_offset_activations_current_layer + layer_size * threadIdx.y + id] = 1.0 / (1.0 + exp(-z_values[layer_offset_z + layer_size * threadIdx.y + id]));
+			activation_values[layer_offset_activations_current_layer + layer_size * blockIdx.x + id] = 1.0 / (1.0 + exp(-z_values[layer_offset_z + layer_size * blockIdx.x + id]));
 		}
```

### Advance the per-input arrays past the whole layer

`kernel.cu` · lines 54–56

```diff
 		// Important to do this outside the Memory Guard
 		layer_offset_weights += shape[shape_index] * shape[shape_index + 1];
 		layer_offset_b += shape[shape_index + 1];
-		layer_offset_z += shape[shape_index + 1] * blockDim.y;
+		layer_offset_z += shape[shape_index + 1] * gridDim.x;
 		layer_offset_activations_input_layer = layer_offset_activations_current_layer;
-		layer_offset_activations_current_layer += shape[shape_index + 1] * blockDim.y;
+		layer_offset_activations_current_layer += shape[shape_index + 1] * gridDim.x;

 		// Call syncthreads so we know that all threads have finished working on the current layer before we take care of the next layer
 		// Try removing this and guess what will happen.
 		__syncthreads();
```

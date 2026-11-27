---
layout: distill
title: Backpropagation of Convolution
date: 2026-10-26 
description: Illustrating the backpropagation of convolution in code.
tags: deepdive
categories: deeplearning

citation:
  key: you2026convbackprop                  # default is a slug of the title

toc: true  # use jekyll-toc plugin to generate toc automatically.

bibliography: 2026-10-20-cnn-backprop.bib

---
<link rel="stylesheet" href="{{ '/assets/css/distill.css' | relative_url }}">

Convolution Neural Networks (CNN) have been proven to succeed in many machine learning areas, specifically in Computer Vision (CV) tasks. The core is a convolution layer which captures local features (edge, corners, textures) from input data(https://en.wikipedia.org/wiki/Convolutional_neural_network).

There are many brilliant CNN tutorials<d-cite key="3b1b2022conv, zhang2023dive, amidi2019cnncheatsheet"></d-cite>, [courses](https://cs231n.github.io/) and summaries<d-cite key="younesi2024comprehensivesurveyconvolutionsdeep"></d-cite>.
This blog post illustrates the back-propagation of the convolution layers, all out, in code.


## The Term "Convolution" {#the-term-convolution}
"Convolution" used in Image Processing or Machine Learning (ML) is slightly different from that in Mathematics. They share the same mechanism under the hood but the kernel in image processing does not get flipped as it would be in mathematical convolution.

Early research work in Deep Learning (DL) used "**(cross-)correlation**" to distinguish it from the mathematical definition, but people in this field tend to use "convolution" for simplicity.

This post keeps the trend and uses "convolution" forward to represent what is actually "cross-correlation".


## Forward Pass {#forward}
Let's review the forward pass of a convolution layer. The following examples use 2D matrices to represent input image and the kernel, and they can be extended to tensors of other dimensions.

We have an input image of shape (5, 7):

![input-image](/assets/img/posts/conv-backprop/ordinary/conv-input-image.png)

and a 3x3 kernel:

![kernel](/assets/img/posts/conv-backprop/ordinary/conv-kernel.png)

Assuming the simpliest setting (**stride=1, no padding, no dilation**), the convolution looks like:

![conv-overview](/assets/img/posts/conv-backprop/ordinary/conv-forward-overview.png)

Or in animation:

<figure>
    <img src="/assets/img/posts/conv-backprop/ordinary/conv-forward.gif" alt="conv-forward">
    <figcaption>Convolution Forward Pass in Animation.</figcaption>
</figure>


It works like this: 

The kernel slides over the input image (from left to right, top down),
At each step, an output element is computed as the sum of the element-wise product of the kernel and the corresponding area of the input image.

The output can thus be viewed as a weighted sum of the input area and the sliding kernel (acting as weights).

Following the steps above, we write the Python code:
```python
import numpy as np

np.random.seed(1337)

# Initialize input image and kernel
input_h, input_w = 5, 7
kernel_h, kernel_w = 3, 3

input_image = np.random.randn(input_h, input_w).astype(np.float32)
kernel = np.random.randn(kernel_h, kernel_w).astype(np.float32)

# Compute output shape
output_h = input_h - kernel_h + 1
output_w = input_w - kernel_w + 1
output = np.zeros((output_h, output_w))

# Convolve
for i in range(0, output_h):
    for j in range(0, output_w):
        output[i, j] = np.sum(input_image[i : i + kernel_h, j : j + kernel_w] * kernel)

print(output)
"""
[[-1.73593211  1.64805746  0.50115454 -5.23332453 -0.51005471]
 [-1.51669359  3.79874992  0.8452915  -3.00826001 -2.96093249]
 [-1.35460305 -0.23096359  2.4693265  -1.84074557 -5.26846313]]
 """
 ```

Let's verify with PyTorch:
```python
import torch
import torch.nn.functional as F

input_image_tensor = torch.tensor(
    # reshape: PyTorch requires (minibatch, in_channels, iH, iW) as the shape for the input image.
    input_image.reshape(1, 1, input_h, input_w), 
    dtype=torch.float32, 
    requires_grad=True,
)
kernel_tensor = torch.tensor(
    # reshape: PyTorch requires (out_channels, in_channels / group, iH, iW) as the shape for the kernel.
    kernel.reshape(1, 1, kernel_h, kernel_w),
    dtype=torch.float32, 
    requires_grad=True,
)
ref = F.conv2d(input_image_tensor, kernel_tensor)

# We will use the autograd later for the backward pass.
ref.retain_grad()

print(np.allclose(output, ref.detach()[0][0].numpy()))  # "True"
```


## Backward Pass {#backward}
Now let's move to the backpropagation, and compute the gradients of the kernel and of the input image.


### Gradients of the kernel {#gradient-kernel}
How should the gradients flow back to the kernel?

Let's first focus on the top-left cell $ kernel[0, 0] $, and see which cells in the input image has it related to and what operations they are:



#### Inspection - Individual Cells {#gradient-kernel-inspection}

- $d\\_kernel[0, 0]$

    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-forward-kernel-0.png" alt="conv-forward-kernel-0">
        <figcaption>Elements in the input image that multiplies with kernel[0, 0] in the forward pass.</figcaption>
    </figure>

    Through the forward pass we can see it multiplies each cell in the highlighted area of the input image and contributes to all cells in the output:

    $$
    input\_image[0, 0] * kernel[0, 0] \Rightarrow output[0, 0] 
    $$

    $$
    input\_image[0, 1] * kernel[0, 0] \Rightarrow output[0, 1]
    $$

    $$
    \cdots
    $$

    $$
    input\_image[2, 4] * kernel[0, 0] \Rightarrow output[2, 4]
    $$

    Note that:
    - We use "$ \Rightarrow $" but not "$ = $" here, as each cell in the output is a sum of 3x3 = 9 products, and a multiplication of $ kernel[0, 0] $ is just one of them.
    - We extract the terms only related to $ kernel[0, 0] $ for the ease of computing derivative as the rest terms do not contribute to its gradient $ d\\_kernel[0, 0] $.


    There are 3x5 = 15 multiplications that involves this top-left cell in the kernel. Each multiplication flows back the gradient separately (recall in multiplication $ a * b = c $, we have $ db = dc * a $, and $ da = dc * b $):


    $$
    d\_kernel[0, 0] = d\_output[0, 0] * input\_image[0, 0]
    $$

    $$
    d\_kernel[0, 0] = d\_output[0, 1] * input\_image[0, 1]
    $$

    $$
    \cdots
    $$

    $$
    d\_kernel[0, 0] = d\_output[2, 4] * input\_image[2, 4]
    $$

    <br>
    In the forward pass $ kernel[0, 0] $ is **scattered** to each cell in the input area, and during the backward pass we need to **sum up the gradients** from all 15 equations to get the correct $ d\\_kernel[0, 0] $: 



    $$
    \begin{align*}
    d\_kernel[0, 0] &= d\_output[0, 0] * input\_image[0, 0] \\
    &+ d\_output[0, 1] * input\_image[0, 1] \\
    &+ \cdots \\
    &+ d\_output[2, 4] * input\_image[2, 4]
    \end{align*}
    $$

    <br>

    Or in code:
    ```python
    d_kernel[0, 0] = np.sum(input_image[0:output_h, 0:output_w] * d_output)
    ```

    > A scattering in the forward pass leads to reduction of gradients in the backward pass<d-footnote>Andrej Karpathy has a nice explanation using the gradient graph in <a href="https://www.youtube.com/watch?v=q8SA3rM6ckI&t=1509s">micrograd</a>.</d-footnote>.

    The gradient can be viewed as an element-wise multiplication of the input image area and the kernel:

    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-backward-kernel-0.png" alt="conv-backward-kernel-0">
        <figcaption>Backward pass of d_kernel[0, 0] can be viewed as an element-wise multiplication of input image area and the kernel.</figcaption>
    </figure>


    Now we have the gradient of the top-left cell in the kernel, and we can extend to all cells in the kernel:

- $d\\_kernel[0, 1]$

    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-forward-kernel-1.png" alt="conv-forward-kernel-1">
        <figcaption>Elements of the input image that multiplies with kernel[0, 1].</figcaption>
    </figure>

    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-backward-kernel-1.png" alt="conv-backward-kernel-1">
        <figcaption>Backward pass of d_kernel[0, 1].</figcaption>
    </figure>

    ```python
    d_kernel[0, 1] = np.sum(input_image[0:output_h, 1:1+output_w] * d_output)
    ```
- $d\\_kernel[1, 0]$


    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-forward-kernel-3.png" alt="conv-forward-kernel-3">
        <figcaption>Elements of the input image that multiplies with kernel[1, 0].</figcaption>
    </figure>

    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-backward-kernel-3.png" alt="conv-backward-kernel-3">
        <figcaption>Backward pass of d_kernel[1, 0].</figcaption>
    </figure>

    ```python
    d_kernel[1, 0] = np.sum(input_image[1:1+output_h, 0:output_w] * d_output)
    ```
    $$ \cdots $$

- $d\\_kernel[2, 2]$

    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-forward-kernel-8.png" alt="conv-forward-kernel-8">
        <figcaption>Elements of the input image that multiplies with kernel[0, 1].</figcaption>
    </figure>

    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-backward-kernel-8.png" alt="conv-backward-kernel-8">
        <figcaption>Backward pass of d_kernel[2, 2].</figcaption>
    </figure>

    ```python
    d_kernel[2, 2] = np.sum(input_image[2:2+output_h, 2:2+output_w] * d_output)
    ```


#### Formula & Implementation {#gradient-kernel-impl}

Having studied the individual cells in the kernel, we can now compute the gradient of the entire kernel:

> The gradient of the kernel is a convolution of the input image and the gradient of the output.

<figure>
    <img src="/assets/img/posts/conv-backprop/ordinary/conv-backward-kernel.gif" alt="conv-backward-kernel">
    <figcaption>Backpropgation the kernel in convolution is also a convolution.</figcaption>
</figure>


In code:
```python
for i in range(0, kernel_h):
    for j in range(0, kernel_w):
        d_kernel[i, j] = np.sum(input_image[i : i + output_h, j : j + output_w] * d_output)
```

Again, let's verify with PyTorch:

- First we need a loss.

    The loss can be in any arbitrary form. Here we use the sum of the output. 

    ```python
    loss = torch.sum(ref)

    # We call PyTorch's autograd engine to flow back the gradients.
    # kernel_tensor.grad now holds the gradients of the kernel.
    loss.backward()

    print(ref.grad)
    """
    tensor([[[[1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1.],
            [1., 1., 1., 1., 1.]]]])
    """
    ```

    We get the gradient of the output - all be `1`s. This is expected as the loss is the sum of all elements in the output (reduction), and the derivative to each element is the coefficient, which is `1` for each (scatter).

    > A reduction in the forward pass leads to gradient being scattered to each element in the backward pass<d-footnote><a href="https://www.youtube.com/watch?v=q8SA3rM6ckI&t=1740s">"An addition is a router that sends gradient equally back to each participant."</a></d-footnote>.

- Substituting the output gradients into the for-loops above gives us:
    ```python
    d_kernel = np.zeros_like(kernel)
    d_output = ref.grad.detach()[0][0].numpy()
    for i in range(0, kernel_h):
        for j in range(0, kernel_w):
            d_kernel[i, j] = np.sum(input_image[i : i + output_h, j : j + output_w] * d_output)
        
    print(d_kernel)
    """
    [[-0.53359306 -5.6544056  -5.7220025 ]
    [ 2.2202642  -1.443075   -2.8827755 ]
    [ 2.0596128  -1.3358352  -1.949244  ]]
    """
    ```

- Finally, check our results are the same as PyTorch:
    ```python
    print(np.allclose(d_kernel, kernel_tensor.grad.detach()[0][0].numpy()))  # True
    ```


### Gradients of the Input Image {#gradient-input-image}

Now let's work on the gradient of the input image.


#### Inspection of individual cells {#gratient-input-image-inspection}

We look at the top left cell of the input image and see what kind of operations it has involved in the forward pass:

- $ d\\_input\\_image[0, 0] $

    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-forward-input-image-0.png" alt="conv-forward-input-image-0">
        <figcaption>Multiplication of input_image[0, 0] in the forward pass.</figcaption>
    </figure>
    
    It turns out this cell only multiplies with one cell in the kernel (also the top-left one) to contribute to $ output[0, 0] $.
    

    $$
    input\_image[0, 0] * kernel[0, 0] \Rightarrow output[0, 0]
    $$

    Thus, the gradient of $ input\\_image[0, 0] $ (using the derivate of multiplication) is:

    $$
    d\_input\_image[0, 0] = d\_output[0, 0] * kernel[0, 0]
    $$

<br>

Let's look at another cell:

- $d\\_input\\_image[0, 1]$

    The cell at row 0, col 1 in the input image multiplies with two cells in the kernel and gives the partial results to the first two cells in the output: 

    - $ input\\_image[0, 1] * kernel[0, 1] \Rightarrow output[0, 0] $

        ![conv-forward-input-image-1-0](/assets/img/posts/conv-backprop/ordinary/conv-forward-input-image-1-0.png)

    - $ input\\_image[0, 1] * kernel[0, 0] \Rightarrow output[0, 1] $

        ![conv-forward-input-image-1-1](/assets/img/posts/conv-backprop/ordinary/conv-forward-input-image-1-1.png)

    Thus, its gradient comes from two terms:

    $$
    \begin{align*}
    d\_input\_image[0, 1] &= d\_output[0, 0] * kernel[0, 1] \\
    &+ d\_output[0, 1] * kernel[0, 0]
    \end{align*}
    $$

    Note that the order of cells in the kernel is reversed as that of the cells in the output.

Let's see two more examples before moving to a formula:

- $d\\_input\\_image[0, 2]$

    This cell multiplies with all 3 cells in the first line of the kernel:

    - $ input\\_image[0, 2] * kernel[0, 2] \Rightarrow output[0, 0] $

        ![conv-forward-input-image-2-0](/assets/img/posts/conv-backprop/ordinary/conv-forward-input-image-2-0.png)

    - $ input\\_image[0, 2] * kernel[0, 1] \Rightarrow output[0, 1] $

        ![conv-forward-input-image-2-1](/assets/img/posts/conv-backprop/ordinary/conv-forward-input-image-2-1.png)

    - $ input\\_image[0, 2] * kernel[0, 0] \Rightarrow output[0, 2] $

        ![conv-forward-input-image-2-2](/assets/img/posts/conv-backprop/ordinary/conv-forward-input-image-2-2.png)

    
    Its gradient comes from 3 terms:

    $$
    \begin{align*}
    d\_input\_image[0, 2] &= d\_output[0, 0] * kernel[0, 2] \\
    &+ d\_output[0, 1] * kernel[0, 1] \\
    &+ d\_output[0, 2] * kernel[0, 0]
    \end{align*}
    $$

- $d\\_input\\_image[2, 2]$

    This cell multiplies with 9 cells in the kernel:


    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-forward-input-image-16.png" alt="conv-forward-input-image-16">
        <figcaption>Elements in the kernel that multiplies with input_image[2, 2] in the forward pass.</figcaption>
    </figure>



{% details Click here to see formula of `input_image[2, 2]` and `d_input_image[2, 2]`. %}

- $ input\\_image[2, 2] * kernel[2, 2] \Rightarrow output[0, 0] $
- $ input\\_image[2, 2] * kernel[2, 1] \Rightarrow output[0, 1] $
- $ input\\_image[2, 2] * kernel[2, 0] \Rightarrow output[0, 2] $
- $ input\\_image[2, 2] * kernel[1, 2] \Rightarrow output[1, 0] $
- $ input\\_image[2, 2] * kernel[1, 1] \Rightarrow output[1, 1] $
- $ input\\_image[2, 2] * kernel[1, 0] \Rightarrow output[1, 2] $
- $ input\\_image[2, 2] * kernel[0, 2] \Rightarrow output[2, 0] $
- $ input\\_image[2, 2] * kernel[0, 1] \Rightarrow output[2, 1] $
- $ input\\_image[2, 2] * kernel[0, 0] \Rightarrow output[2, 2] $

Its gradient:

$$
\begin{align*}
d\_input\_image[0, 2] &= d\_output[0, 0] * kernel[2, 2] \\
&+ d\_output[0, 1] * kernel[2, 1] \\
&+ d\_output[0, 2] * kernel[2, 0] \\
&+ d\_output[1, 0] * kernel[1, 2] \\
&+ d\_output[1, 1] * kernel[1, 1] \\
&+ d\_output[1, 2] * kernel[1, 0] \\
&+ d\_output[2, 0] * kernel[0, 2] \\
&+ d\_output[2, 1] * kernel[0, 1] \\
&+ d\_output[2, 2] * kernel[0, 0]
\end{align*}
$$
{% enddetails %}
    

#### Implementation {#gradient-input-image-impl}

The gradient of the input image looks similar to that of the kernel. We can probably also represent it in a convolution form. Before that, there are 2 points that need to be clarified.

1. The order of elements in the kernel is reversed to that in the output.

   This is most obvious in the $ d\\_input\\_image[2, 2] example, and it is true for all cells in the input image (though only a few examples are presented above).

   This reverse order requires us to rotate the kernel by $ 180^\circ$ before multiplying $ d\\_output $. In other words, the kernel needs to be flipped both horizontally and vertically.

    <figure>
        <img src="/assets/img/posts/conv-backprop/ordinary/conv-backward-input-image-16.png" alt="conv-backward-input-image-16">
        <figcaption>Backpropgation of d_input_image[2, 2] is an element-wise multiplication of d_output and the flipped kernel.</figcaption>
    </figure>


    In Python, NumPy allows us to flip the kernel using `np.flip`:

    ```python
    flipped_kernel = np.flip(kernel, axis=(0, 1))
    ```

    and the gradient can be represented as:

    ```python
    d_input_image[i, j] = np.sum(d_output_image[i : i + kernel_h, j : j + kernel_w] * flipped_kernel)
    ```

2. The number of products that sum up to gradient is different per cell in the input image.

    - cells at the four corners have only 1 term;
    - cells on the four edges have 2 or 3 terms;
    - cells in the middle have 9 terms.

    This is because there was no padding in the forward pass, and the number of kernel cells that multiply the input image varies. On the edges or at corners, not all kernel cells are involved during forward pass.

    To handle those edge cases, we can use padding.

    Padding is a technique by adding empty cells before convolution to alter the dimension of the output.
    An advantage of padding here is that cells at the edge / corner can share the same logic as middle cells. No `if-else` blocks are required.

    We apply "Full Padding" to the $ d\\_output $. That is, we expand this matrix by 2 at each direction (up, down, left, right) with value `0`.

    ```python
    pad_h, pad_w = 2, 2
    d_padded_output_image = np.pad(d_output, ((pad_h,), (pad_w,)), mode="constant", constant_values=(0, 0))
    ```


With the two points clarified, we can represent the gradient of the input image as convolution:

> The gradient of input image is a convolution of the fully padded gradient of output, and the spatially flipped kernel.

(Note this matches the mathematical convolution definition).

<figure>
    <img src="/assets/img/posts/conv-backprop/ordinary/conv-backward-input-image.gif" alt="conv-backward-input-image">
    <figcaption>Backward pass of the input image.</figcaption>
</figure>


We give code below and verify with PyTorch:

```python
# pad d_output
pad_h, pad_w = 2, 2
d_padded_output_image = np.pad(d_output, ((pad_h,), (pad_w,)), mode="constant", constant_values=(0, 0))

# flip kernel
flipped_kernel = np.flip(kernel, axis=(0, 1))

# convolve
d_input_image = np.zeros_like(input_image)
for i in range(0, input_h):
    for j in range(0, input_w):
        d_input_image[i, j] = np.sum(d_padded_output_image[i : i + kernel_h, j : j + kernel_w] * flipped_kernel)

# check with PyTorch
print(np.allclose(d_input_image, input_image_tensor.grad.detach()[0][0].numpy()))  # True
```

## Summary {#summary}
I had this idea of writing the backward pass of convolution when I read 
[Nielson's tutorial](http://neuralnetworksanddeeplearning.com/chap6.html#convolutional_neural_networks_in_practice), where all the backpropagations were written by hand both in formula and in code, except for CNNs (Theano was used).

This post does not serve to be the optimal kernel and one should not use it as reference in production codebase.
Still, I think it is a great practice to work out by oneself.

Two takeaways:

- The derivative of a convolution is also a convolution.

    You may ask why is that? Well, convolution (or more precisely, cross-correlation) itself can be divided into primitive operations of multiplication and addition, whose derivatives are also primitive. The "scatter & reduce" exchange between the forward and backward pass also fits perfectly in this operation.


- The gradients of the two operands are of different forms.

    Specifically, the gradient of the input image requires full padding and a flipped kernel (called "Tranposed Convolution").

    If we represent convolution as matrix multiplication $ C = AB $<d-footnote>Actually that is how <a href="https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/ConvolutionMM2d.cpp#L275-L283">deep learning frameworks implement convolution</a> to leverage GEMM libraries and kernels for efficiency and parallelism purposes.</d-footnote><d-footnote>One way to <a href="https://d2l.ai/chapter_computer-vision/transposed-conv.html">convert convolution to matrix multiplication</a> is to extend the kernel by duplicating it and then inserting 0s in the rest cells.</d-footnote>, we can see the derivative to 1st operand is a transpose of the 2nd operand: $ \frac{\partial C}{\partial A} = B^T $, which can be converted back to the flipped kernel.


In the next post we will apply variants: **Stride**, **Padding**, and **Dilation** to convolution, and see how the gradients will change.


## Further Readings {#further-readings}
- Google DeepMind points out `AllGather` and `ReduceScatter` are [derivatives of each other](https://jax-ml.github.io/scaling-book/sharding/#more-about-the-reducescatter), which correlates to what we covered above that scatter and reduce get exchanged in forward and backward pass.
- Matt Kleinsmith's note on [different viewpoints](https://medium.com/impactai/cnns-from-different-viewpoints-fab7f52d159c) of CNNs.
- John Lambert also has a [great note about the backpropgation of conv layers](https://johnwlambert.github.io/conv-backprop/).
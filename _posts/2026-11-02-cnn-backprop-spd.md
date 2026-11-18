---
layout: distill
title: Backpropagation of Convolution - Variants
date: 2026-11-02
description: Stride, Padding, and Dilation
tags: formatting diagrams
categories: deeplearning

tikzjax: true
typograms: true

citation:
  key: you2026convbackpropspd                  # default is a slug of the title

toc: true  # use jekyll-toc plugin to generate toc automatically.

bibliography: 2026-10-20-cnn-backprop.bib

_styles: >


---
<link rel="stylesheet" href="{{ '/assets/css/distill.css' | relative_url }}">

In the [previous post]({% post_url 2026-10-26-cnn-backprop %}) we worked through the back-propagation of a convolution layer, and the gradients of the input image and the kernel.

In this post we will introduce three variants: **Stride**, **Padding**, and **Dilation** to the convolution, and see how the derivatives change w.r.t. variants.


## Forward Pass {#forward-pass}

We first review the forward pass of those variants.


### Stride {#forward-pass-stride}

Rather than moving one step at time, the kernel can **skip pixels** from the input image when sliding over it.
The number of rows or columns that is traversed per slide is referred to as "**stride**".
In the basic setting (as in the previous post), **stride** is equal to 1.

Strided convolution (with stride > 1) can be used for downsampling or for computational efficiency<d-cite key="zhang2023dive"></d-cite>.
It can be applied in either axis, or both.

If we reuse our exmaple of input image of shape `(5, 7)` and kernel of `(3, 3)` :

- `stride_h = 1, stride_w = 2`

<figure>
    <img src="/assets/img/posts/conv-backprop/stride/conv-forward-stride-1-2.gif" alt="conv-forward-stride-1-2">
    <figcaption>Strided Convolution (stride_h=1, stride_w=2).</figcaption>
</figure>



- `stride_h = 2, stride_w = 1`

<figure>
    <img src="/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-1.gif" alt="conv-forward-stride-2-1">
    <figcaption>Strided Convolution (stride_h=2, stride_w=1).</figcaption>
</figure>


- `stride_h = 2, stride_w = 2`

<figure>
    <img src="/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2.gif" alt="conv-forward-stride-2-2">
    <figcaption>Strided Convolution (stride_h=2, stride_w=2).</figcaption>
</figure>


Code looks like (for simplicity, only the crucial block is displayed):
```python
for i in range(0, output_h):
    for j in range(0, output_w):
        row = i * stride_h  # these two lines specifies the starting point of the slide.
        col = j * stride_w  # the rest are the same as before.
        output[i, j] = np.sum(input[row : row + kernel_h, col : col + kernel_w] * kernel)
```

where the shape of the output is defined as:
```python
output_h = (input_h - kernel_h) // stride_h + 1
output_w = (input_w - kernel_w) // stride_w + 1
```


### Padding {#forward-pass-padding}

Padding is a technique to perserve the spatial dimensions of the output by [adding additional empty elements around the **input image**](https://d2l.ai/chapter_convolutional-neural-networks/padding-and-strides.html).

We covered one type of padding when working on [gradient of the input image]({% post_url 2026-10-26-cnn-backprop %}#gradient-input-image-impl), where we added 2 lines of empty cells around the original matrix.


Theorically one can add arbitrary padding lines to any axis to the matrix. Of all the paddings, there are [3 types that are used frequently](https://www.johnloomis.org/ece563/notes/filter/conv/convolution.html):

- A **Valid** padding means no padding. It is the basic case that we have been working on previously.

    {% include figure.liquid path="/assets/img/posts/conv-backprop/padding/conv-forward-valid-padding.png" class="img-fluid rounded z-depth-0" zoomable=false caption="Valid Padding" %}


- A **Same** padding ensures the output to have the same shape as the input image.

    {% include figure.liquid path="/assets/img/posts/conv-backprop/padding/conv-forward-same-padding.png" class="img-fluid rounded z-depth-0" zoomable=false caption="Same Padding" %}


- **Full** padding maximizes the output size by allowing each cell of the kernel to interact with each cell of the input image during convolution.

    The one applied to $d\\_output$ [when computing the gradient of the input image]({% post_url 2026-10-26-cnn-backprop %}#gradient-input-image-impl) was a **full** padding.

    {% include figure.liquid path="/assets/img/posts/conv-backprop/padding/conv-forward-full-padding.png" class="img-fluid rounded z-depth-0" zoomable=false caption="Full Padding" %}

NumPy allows us to pad a matrix on arbitrary axis easily:
```python
input_image = np.pad(input_image, ((pad_h,), (pad_w,)), mode="constant", constant_values=(0, 0))
```
where we only need to specify `pad_h` and `pad_w`, and the convolution code is the same as before.

```python
# valid padding
pad_h = pad_w = 0

# same padding
pad_h, pad_w = (kernel_h - 1) // 2, (kernel_w - 1) // 2  # only works for balanced setup.

# full padding
pad_h, pad_w = kernel_h - 1, kernel_w - 1
```

### Dilation {#forward-pass-dilation}

Dilation **expands the kernel by inserting gaps or 0s** between its elements before performing the convolution.

It is also one way to downsample or to improve computational efficiency by enlarging the kernel's receptive field without introducing additional parameters<d-cite key="younesi2024comprehensivesurveyconvolutionsdeep"></d-cite>.

Dilation can be applied to any axis, the same ss stride and padding.

- `dilation_h = 1, dilation_w = 2`

    {% include figure.liquid path="/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2.gif" class="img-fluid rounded z-depth-0" zoomable=false caption="Dilated Convolution (dilation_h=1, dilation_w=2)" %}

- `dilation_h = 2, dilation_w = 1`

    {% include figure.liquid path="/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-2-1.gif" class="img-fluid rounded z-depth-0" zoomable=false caption="Dilated Convolution (dilation_h=2, dilation_w=1)" %}

- `dilation_h = 2, dilation_w = 2`

    {% include figure.liquid path="/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-2-2.gif" class="img-fluid rounded z-depth-0" zoomable=false caption="Dilated Convolution (dilation_h=2, dilation_w=2)" %}


As padding is applied to the input image, dilation is applied to the **kernel**:

```python
dilated_kernel = np.zeros(
    (
        # expanding the kernel by reserving gaps between elements.
        kernel_h + (dilation_h - 1) * (kernel_h - 1),
        kernel_w + (dilation_w - 1) * (kernel_w - 1)
    ),
)
for i in range(0, kernel_h):
    for j in range(0, kernel_w):
        dilated_kernel[i * dilation_h, j * dilation_w] = kernel[i, j]
```

### Combining Variants
From now on, we can write our own `conv2d` with optional variants. 

We can see it pads the input image, dilates the kernel, and applies strided convolution:
```python
def conv2d(input_image, kernel, stride=None, padding=None, dilation=None):
    assert len(input_image.shape) == 2 and len(kernel.shape) == 2, "Only 2D matrices are supported."

    # Pad Input
    pad_h, pad_w = extract_variants(padding, default=0)
    input_image = np.pad(input_image, ((pad_h,), (pad_w,)), mode="constant", constant_values=(0, 0))

    # Dilate Kernel
    kernel = dilate(kernel, dilation)

    # Stride
    stride_h, stride_w = extract_variants(stride, default=1)

    # Output
    input_image_h, input_image_w = input_image.shape
    kernel_h, kernel_w = kernel.shape
    output_h = (input_image_h - kernel_h) // stride_h + 1
    output_w = (input_image_w - kernel_w) // stride_w + 1
    output = np.zeros((output_h, output_w))

    for i in range(0, output_h):
        for j in range(0, output_w):
            row = i * stride_h
            col = j * stride_w
            output[i, j] = np.sum(input_image[row : row + kernel_h, col : col + kernel_w] * kernel)

    return output
```

where `dilate` looks like:
{% details Click here to see the `dilate` function. %}
```python
def dilate(kernel, dilation):
    dilation_h, dilation_w = extract_variants(dilation, default=1)
    kernel_h, kernel_w = kernel.shape
    dilated_kernel = np.zeros(
        (
            kernel_h + (dilation_h - 1) * (kernel_h - 1),
            kernel_w + (dilation_w - 1) * (kernel_w - 1),
        )
    )
    for i in range(0, kernel_h):
        for j in range(0, kernel_w):
            dilated_kernel[i * dilation_h, j * dilation_w] = kernel[i, j]

    return dilated_kernel
```
{% enddetails %}


The function `extract_variants` gets the horizontal and vertical values of the stride/padding/dilation: 
(simplified version though - no padding mode is supported - as the goal of this blog is to explain the backward pass of the convolution with variants)
{% details Click here to see the `extract_variants` help function: %}

```python
def extract_variants(variants=None, default=0):
    if not variants:
        h = w = default
    elif isinstance(variants, int):
        h = w = variants
    elif len(variants) == 2:
        h, w = variants
    else:
        raise Exception(f"Unsupported variants: {variants}.")
    return h, w
```
{% enddetails %}


{% details Click here to see PyTorch verification: %}
We verify with PyTorch:

```python
import numpy as np
import torch
import torch.nn.functional as F


input_h, input_w = 5, 7
kernel_h, kernel_w = 3, 3

input_image = np.random.randn(input_h, input_w).astype(np.float32)
kernel = np.random.randn(kernel_h, kernel_w).astype(np.float32)

input_image_tensor = torch.tensor(
    input_image.reshape(1, 1, input_h, input_w),
    dtype=torch.float32,
    requires_grad=True,
)
kernel_tensor = torch.tensor(
    kernel.reshape(1, 1, kernel_h, kernel_w),
    dtype=torch.float32,
    requires_grad=True,
)

# Basic setting - no variants
print(np.allclose(conv2d(input_image, kernel), F.conv2d(input_image_tensor, kernel_tensor).detach().numpy()))

# Apply variants
print(
    np.allclose(
        conv2d(input_image, kernel, stride=(1, 2), padding=(2, 2), dilation=(3, 1)),
        F.conv2d(input_image_tensor, kernel_tensor, stride=(1, 2), padding=(2, 2), dilation=(3, 1)).detach().numpy(),
    )
)
```
{% enddetails %}

We will see that writing our own `conv2d` helps verifying the gradients below.


## Backward Pass

### Gradients of Strided Convolution

To see how gradients of the kernel and the input image look like in a strided convolution, we will take `(stride_h, stride_w) = (2, 2)` as an example.

We will reuse the same approach in the previous blog - (1) look at an individual cell, (2) check which elements it multiplies in the forward pass, (3) get its gradients, and (4) use the same way to other cells the entire matrix.


#### Kernel

Taking the top-left cell in the kernel $kernel[0, 0]$ as an example, 
we can see there are 6 elements in the input image (highlighted) that have multiplied with this cell:

{% include figure.liquid path="/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2-kernel-0.png" class="img-fluid rounded z-depth-0" zoomable=false caption="Elements of the input image that multiplies with the 1st cell in the kernel (stride_h=2, stride_w=2)" %}


The results are scattered into each cell of the output:


- $$ \begin{align*} input\_image [0, 0] * kernel [0, 0] \Rightarrow output [0, 0] \end{align*} $$
- $$ \begin{align*} input\_image [0, 2] * kernel [0, 0] \Rightarrow output [0, 1] \end{align*} $$
- $$ \begin{align*} input\_image [0, 4] * kernel [0, 0] \Rightarrow output [0, 2] \end{align*} $$
- $$ \begin{align*} input\_image [2, 0] * kernel [0, 0] \Rightarrow output [1, 0] \end{align*} $$
- $$ \begin{align*} input\_image [2, 2] * kernel [0, 0] \Rightarrow output [1, 1] \end{align*} $$
- $$ \begin{align*} input\_image [2, 4] * kernel [0, 0] \Rightarrow output [1, 2] \end{align*} $$

Thus, the gradient of the top-left cell in the kernel is the sum of 6 terms 
("*A scattering in the forward pass leads to reduction of gradients in the backward pass.*"):


$$
\begin{align*}
d\_kernel[0, 0] &= d\_input\_image[0, 0] * d\_output[0, 0] \\
  &+ d\_input\_image[0, 2] * d\_output[0, 1] \\
  &+ d\_input\_image[0, 4] * d\_output[0, 2] \\
  &+ d\_input\_image[2, 0] * d\_output[1, 0] \\
  &+ d\_input\_image[2, 2] * d\_output[1, 1] \\
  &+ d\_input\_image[2, 4] * d\_output[1, 2]
\end{align*}
$$

Representing it in an element-wise multiplication form:

{% include figure.liquid path="/assets/img/posts/conv-backprop/stride/conv-backward-stride-2-2-kernel-0.png" class="img-fluid rounded z-depth-0" zoomable=false caption="The gradient of kernel[0, 0] in an element-wise multipliation form." %}

Comparing it to the [gradient of the kernel when stride is 0]({% post_url 2026-10-26-cnn-backprop %}#gradient-kernel-inspection), we can see that they look similar, only that now the kernel is dilated by `(2, 2)`.

Following this way, we get the gradient of all the rest cells in the kernel:

{% include figure.liquid path="/assets/img/posts/conv-backprop/stride/conv-backward-stride-2-2-kernel.gif" class="img-fluid rounded z-depth-0" zoomable=false caption="The gradient of kernel in an convolution form." %}


Looking at it with [the dilation](#forward-pass-dilation) above, we can conclude:

> The gradient of kernel in a strided convolution is the dilated convolution of the input image and the gradient of the output.

Let's verify with PyTorch:
```python
stride_h, stride_w = 2, 2

ref = F.conv2d(input_image_tensor, kernel_tensor, stride=(stride_h, stride_w))
ref.retain_grad()

# forward pass
output = conv2d(input_image, kernel, stride=(stride_h, stride_w))
print(np.allclose(output, ref.data.detach()[0][0].numpy()))

# backward pass
loss = torch.sum(ref)
loss.backward()

d_output = ref.grad.detach()[0][0].numpy()
# stride in forward pass -> dilation in backward pass
d_kernel = conv2d(input_image, d_output, dilation=(stride_h, stride_w))
print(np.allclose(d_kernel, kernel_tensor.grad.detach()[0][0].numpy()))  # True
```


<br>

#### Input Image

- $ d\\_input\\_image[0, 0] $

    The top-left cell in the input image only multiplies with $kernel[0, 0]$ in the forward pass:

    $$ \begin{align*} input\_image[0, 0] * kernel[0, 0] \Rightarrow output[0, 0] \end{align*} $$

    ![conv-forward-stride-2-2-input-image-0](/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2-input-image-0.png)

    Thus, its gradient $ d\\_input\\_image[0, 0] = d\\_output[0, 0] * kernel[0, 0] $.


- $d\\_input\\_image[0, 1]$

    The next cell also only multiplies one element from the kernel in the forward pass:

    $$ \begin{align*} input\_image[0, 1] * kernel[0, 1] \Rightarrow output[0, 0] \end{align*} $$

    ![conv-forward-stride-2-2-input-image-1](/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2-input-image-1.png)

    Its gradient $ d\\_input\\_image[0, 1] = d\\_output[0, 1] * kernel[0, 0] $.


- $d\\_input\\_image[0, 2]$

    This cell is involved in two multiplications:

    $$ \begin{align*} input\_image[0, 2] * kernel[0, 2] \Rightarrow output[0, 0] \end{align*} $$

    ![conv-forward-stride-2-2-input-image-2-0](/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2-input-image-2-0.png)

    and

    $$ \begin{align*} input\_image[0, 2] * kernel[0, 0] \Rightarrow output[0, 1] \end{align*} $$

    ![conv-forward-stride-2-2-input-image-2-1](/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2-input-image-2-1.png)

    Its gradient is the sum of two terms:

    $$
    \begin{align*}
    d\_input\_image[0, 2] &= d\_output[0, 0] * kernel[0, 2] \\
    &+ d\_output[0, 1] * kernel[0, 0]
    \end{align*}
    $$


- $ d\\_input\\_image[2, 2] $

    This cell is involved in four multiplications:

    - $ input\\_image[2, 2] * kernel[2, 2] \Rightarrow output[0, 0] $

    ![conv-forward-stride-2-2-input-8-0](/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2-input-image-8-0.png)


    - $ input\\_image[2, 2] * kernel[2, 0] \Rightarrow output[0, 1] $

    ![conv-forward-stride-2-2-input-8-1](/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2-input-image-8-1.png)


    - $ input\\_image[2, 2] * kernel[0, 2] \Rightarrow output[1, 0] $
    ![conv-forward-stride-2-2-input-8-2](/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2-input-image-8-2.png)


    - $ input\\_image[2, 2] * kernel[0, 0] \Rightarrow output[1, 1] $
    ![conv-forward-stride-2-2-input-8-3](/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2-input-image-8-3.png)


    Putting them all together:

    ![conv-forward-stride-2-2-input-8](/assets/img/posts/conv-backprop/stride/conv-forward-stride-2-2-input-image-8.png)

    , and its gradient comes from all 4 terms:

    $$
    \begin{align*}
    d\_input\_image[2, 2] &= d\_output[0, 0] * kernel[2, 2] \\
    &+ d\_output[0, 1] * kernel[2, 0] \\
    &+ d\_output[1, 0] * kernel[0, 2] \\
    &+ d\_output[1, 1] * kernel[0, 0]
    \end{align*}
    $$

    , which can also be viewed as an element-wise multiplication, of $ d\\_ouput $ dilated by `(stride_h, stride_w)`, and flipped $ kernel $.

    {% include figure.liquid path="/assets/img/posts/conv-backprop/stride/conv-backward-stride-2-2-input-image-8.png" class="img-fluid rounded z-depth-0" zoomable=false caption="Gradients of input_image[2, 2] of strided convolution in a element-wise multiplication form." %}



To extend to all cells in the input image, we will need to (full) pad the $ d\\_output $ to cover the edge cases.

{% include figure.liquid path="/assets/img/posts/conv-backprop/stride/conv-backward-stride-2-2-input-image.gif" class="img-fluid rounded z-depth-0" zoomable=false caption="Gradients of input_image of strided convolution (stride_h=2, stride_w=2)." %}


Up until now, we can see the gradient of the input image in a strided convolution is very similar to the unstrided one.

> The gradient of the input image in a strided convolution is a convolution of the fully padded, dilated gradient of the output, and the spatially flipped kernel.

We verify with PyTorch:
```python
stride_h, stride_w = 2, 2
ref = F.conv2d(input_image_tensor, kernel_tensor, stride=(stride_h, stride_w))
ref.retain_grad()

# forward pass
output = conv2d(input_image, kernel, stride=(stride_h, stride_w))
print(np.allclose(output, ref.data.detach()[0][0].numpy()))  # True

# backward pass
loss = torch.sum(ref)
loss.backward()

d_output = ref.grad.detach()[0][0].numpy()
rotated_kernel = np.flip(kernel, axis=(0, 1))
d_input_image = conv2d(
    dilate(d_output, dilation=(stride_h, stride_w)),
    rotated_kernel,
    padding=(2, 2),  # full padding
)
print(np.allclose(d_input_image, input_image_tensor.grad.detach()[0][0].numpy()))  # True
```

<br>

### Gradients when Padding Is Used {#padding-gradient}


#### Kernel {#padding-gradient-kernel}

In the forward pass, only the input image is padded, and the kernel does not change, **nor the way they convolve**.
Thus the forward pass can be viewed as a ordinary convolution of the padded input image with the kernel.

Following our conclusion in [gradient of the kernel]({% post_url 2026-10-26-cnn-backprop %}#gradient-kernel) in the previous post, we have:

> The gradient of the kernel in a convolution where the input image is padded is a convolution of the **padded** input image and the gradient of the output.

Let's verify by applying an arbitrary padding, say `(pad_h=1, pad_w=2)`.

```python
pad_h, pad_w = 1, 2
ref = F.conv2d(input_image_tensor, kernel_tensor, padding=(pad_h, pad_w))
ref.retain_grad()

# forward pass
output = conv2d(input_image, kernel, padding=(pad_h, pad_w))
print(np.allclose(output, ref.data.detach()[0][0].numpy()))

# backward pass
loss = torch.sum(ref)
loss.backward()

d_output = ref.grad.detach()[0][0].numpy()
d_kernel = conv2d(input_image, d_output, padding=(pad_h, pad_w))
print(np.allclose(d_kernel, kernel_tensor.grad.detach()[0][0].numpy()))  # True
```

<br>

#### Input image

Following our conclusion in [gradient of the input image]({% post_url 2026-10-26-cnn-backprop %}#gradient-input-image-impl) from the previous post,

> The gradient of the padded input image is a convolution of the fully padded gradient of the output and the spatially flipped kernel.

```python
# ...
# loss.backward()

d_output = ref.grad.detach()[0][0].numpy()

rotated_kernel = np.flip(kernel, axis=(0, 1)) # rotate kernel
d_input_image = conv2d(d_output, rotated_kernel, padding=2) # full padding
print(
    np.allclose(
        # The padded area in the input image should have gradient set to 0.
        d_input_image[pad_h : input_h + pad_h, pad_w : input_w + pad_w],
        input_image_tensor.grad.detach()[0][0].numpy(),
    )
)
```


<br>

### Gradients of Dilated Convolution

We will use [`(dilation_h, dilation_w) = (1, 2)`](#forward-pass-dilation) as an example. It should work the same way for other cases.


#### Kernel

We look at cells in the kernel:

- $ d\\_kernel[0, 0] $

    It multiplies with 9 elements from the input image (highlighted in <span style="background-color:#ffb703">Orange</span>). 

    ![conv-forward-dilation-1-2-kernel-0](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-kernel-0.png)

    Thus its gradient is the sum of those 9 terms, which can be represented in element-wise multiplication of the highlighted area in $ input\\_image $ and $ d\\_output $:

    ![conv-backward-dilation-1-2-kernel-0](/assets/img/posts/conv-backprop/dilation/conv-backward-dilation-1-2-kernel-0.png)


- $ d\\_kernel[0, 1] $

    Again there are 9 elements from the input image involved, starting from `[0, 2]` as the kernel is dilated by `(1, 2)` in the forward pass.

    ![conv-forward-dilation-1-2-kernel-1](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-kernel-1.png)

    Its gradient can be represented as:

    ![conv-backward-dilation-1-2-kernel-1](/assets/img/posts/conv-backprop/dilation/conv-backward-dilation-1-2-kernel-1.png)


- $ d\\_kernel[0, 4] $

    This center cell also multiplies with 9 elements from the center of the input image:

    ![conv-forward-dilation-1-2-kernel-4](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-kernel-4.png)

    And its gradient:
    ![conv-backward-dilation-1-2-kernel-4](/assets/img/posts/conv-backprop/dilation/conv-backward-dilation-1-2-kernel-4.png)

Putting all cells in the kernel together:

![conv-backward-dilation-1-2-kernel](/assets/img/posts/conv-backprop/dilation/conv-backward-dilation-1-2-kernel.gif)

> The gradient of the kernel in a dilated convolution is a strided convolution of the input image and the gradient of the output.

This is nice - we have seen previously that stride in forward pass leads to dilation in backward pass, and now vice versa.

We verify with PyTorch:
```python
dilation_h, dilation_w = 2, 2
ref = F.conv2d(input_image_tensor, kernel_tensor, dilation=(dilation_h, dilation_w))
ref.retain_grad()

# forward pass
output = conv2d(input_image, kernel, dilation=(dilation_h, dilation_w))
print(np.allclose(output, ref.data.detach()[0][0].numpy()))  # True

# backward pass
loss = torch.sum(ref)
loss.backward()

d_output = ref.grad.detach()[0][0].numpy()
# dilation in forward pass -> stride in backward pass
d_kernel = conv2d(input_image, d_output, stride=(dilation_h, dilation_w))
print(np.allclose(d_kernel, kernel_tensor.grad.detach()[0][0].numpy()))  # True
```


<br>

#### Input Image

We will look at 4 cells from the input image.

Since the gradient of the input image has padding and rotation, the elements from kernel that are involved in the computation are always scattered, so we have to look at them separately.

- $ d\\_input\\_image[0, 0] $

    The 1st cell multiplies with kernel[0, 0]. Straghtforward.

    - $ input\\_image[0, 0] * kernel[0, 0] \Rightarrow output[0, 0] $

        ![conv-forward-dilation-1-2-input-image-0](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-0.png)


- $ d\\_input\\_image[0, 1] $

    The next cell still multiplies with kernel[0, 0].

    - $ input\\_image[0, 1] * kernel[0, 0] \Rightarrow output[0, 1] $

        ![conv-forward-dilation-1-2-input-image-1](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-1.png)

- $ d\\_input\\_image[1, 0] $

    This cell has 2 multiplications:

    - $ input\\_image[1, 0] * kernel[1, 0] \Rightarrow output[0, 0] $

        ![conv-forward-dilation-1-2-input-image-7-0](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-7-0.png)

    - $ input\\_image[1, 0] * kernel[0, 0] \Rightarrow output[1, 0] $

        ![conv-forward-dilation-1-2-input-image-7-1](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-7-1.png)

- $ d\\_input\\_image[2, 2] $

    This cell multiplies with 6 elements from the kernel:

    - $ input\\_image[2, 2] * kernel[2, 1] \Rightarrow output[0, 0] $
        ![conv-forward-dilation-1-2-input-image-16-0](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-16-0.png)

    - $ input\\_image[2, 2] * kernel[2, 0] \Rightarrow output[0, 2] $
        ![conv-forward-dilation-1-2-input-image-16-1](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-16-1.png)

    - $ input\\_image[2, 2] * kernel[1, 1] \Rightarrow output[1, 0] $
        ![conv-forward-dilation-1-2-input-image-16-2](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-16-2.png)

    - $ input\\_image[2, 2] * kernel[1, 0] \Rightarrow output[1, 2] $
        ![conv-forward-dilation-1-2-input-image-16-3](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-16-3.png)

    - $ input\\_image[2, 2] * kernel[0, 1] \Rightarrow output[2, 0] $
        ![conv-forward-dilation-1-2-input-image-16-4](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-16-4.png)

    - $ input\\_image[2, 2] * kernel[0, 0] \Rightarrow output[2, 2] $
        ![conv-forward-dilation-1-2-input-image-16-5](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-16-5.png)

    Grouping all 6 elements together, we get:

    ![conv-forward-dilation-1-2-input-image-16](/assets/img/posts/conv-backprop/dilation/conv-forward-dilation-1-2-input-image-16.png)

    Note that,

    - The order of kernel elements is reversed as that of the output elements.
        <br>
        This means that in the backward pass we need to rotate the kernel (which should be familiar).

    - There is a gap between column 0 and column 2 in the output (and thus $ d\\_output $).
        <br>
        This leads to dilation to the kernel in the backward pass. Specifically, the kernel should be dilated by `(dilation_h, dilation_w)`.

    ![conv-backward-dilation-1-2-input-image-16](/assets/img/posts/conv-backprop/dilation/conv-backward-dilation-1-2-input-image-16.png)


To fully integrate all input image cells, we need to pad the $ d\\_output $ to handle edge cases, like we did for all gradients of the input image previously.

Given it is a full padding, and the kernel size now is `(3, 5)` after dilation, the padding should be `(3-1 = 2, 5-1 = 4)`, which is `(2 * dilation_h, 2 * dilation_w)`.

![conv-backward-dilation-1-2-input-image](/assets/img/posts/conv-backprop/dilation/conv-backward-dilation-1-2-input-image.gif)

> The gradient of the input image in a dilated convolution is a convolution of the fully padded gradient of the output and the spatially flipped dilated kernel.

Let's verify with PyTorch
```python
dilation_h, dilation_w = 1, 2
ref = F.conv2d(input_image_tensor, kernel_tensor, dilation=(dilation_h, dilation_w))
ref.retain_grad()

# forward pass
output = conv2d(input_image, kernel, dilation=(dilation_h, dilation_w))
print(np.allclose(output, ref.data.detach()[0][0].numpy()))  # True

# backward pass
loss = torch.sum(ref)
loss.backward()

d_output = ref.grad.detach()[0][0].numpy()
rotated_kernel = np.flip(kernel, axis=(0, 1))
d_input_image = conv2d(
    d_output,
    rotated_kernel,
    padding=(2 * dilation_h, 2 * dilation_w),
    dilation=(dilation_h, dilation_w),
)
print(np.allclose(d_input_image, input_image_tensor.grad.detach()[0][0].numpy()))  # True
```



## Takeaways

Now we have finished the analyses of the backward pass of strided, padded, and dilated convolutions, and worked out the gradients of the kernel and the input image.

- We see that their **gradients** can still be represented in a **convolution form**, the same as the ordinary version in the [previous post]({% post_url 2026-10-26-cnn-backprop %}#summary).
This is not surprising as adding variants to convolution does not change its core as **composition of multiplication and addition**. The variants only change the connection of elements from the input image and the kernel, resulting in the corresponding changes in backward pass.

- When computing the gradient of the kernel, the **stride and dilation get exchanged** in the forward and backward pass.

    - Strided convolution in the forward pass means the scattering spans in a wider range, skipping some cells, which leads to dilated convolution in the backward pass.

    - Dilated convolution, on the other hand, modifies the kernel structure. The ordinary convolution backward pass (no stride) gives the gradients of the dilated kernel, and one needs to skip the gaps by adding stride to recover the original kernel structure.

    - Padding only determines the shape of the output. Since it does not change how the kernel slides over the input image, the way how gradients are computed remain the same as in the base setting.

## Further Readings and Resources

This post does not aim at teaching how to write the backpropgation of convolution in practice, nor providing a state-of-the-art kernel implementation.
Machine learning frameworks like PyTorch / Tensorflow handle this delibrately with autograd engines on various backends<d-footnote>Convolution is almost never done by definition as in this post. Even the slowest version <a href="https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/ConvolutionMM2d.cpp#L275-L283">converts convolution into matrix multiplication</a> and uses the high performant GEMM libraries.</d-footnote>. 

Still, this post serves as a good exercise to understand the underlying behavior during backpropagation of convolution. 

- Readers are encouraged to try an autograd engine with all primitive operations<d-cite key="karpathy2022micrograd"></d-cite> to solve the backward pass of convolution.
- Edward Yang made an [interactive visualizer](https://ezyang.github.io/convolution-visualizer/) so one can play with variants.
- Convolution in a [3D view](https://hannibunny.github.io/mlbook/neuralnetworks/convolutionDemos.html).
- An introduction on implementing convolution in CUDA<d-cite key="hwu2022pmpp"></d-cite>.
- High performant frameworks use dedicated kernels for conv1d, conv2d, and conv3d. NVIDIA GPU users can check [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/api/cudnn-cnn-library.html) and [CUTLASS](https://docs.nvidia.com/cutlass/4.7.0/media/docs/cpp/implicit_gemm_convolution.html).



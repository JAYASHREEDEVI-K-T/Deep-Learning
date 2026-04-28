# 🧠 Deep Learning Notebooks

A structured collection of hands-on deep learning experiments and implementations, covering foundational concepts through advanced architectures — all built and executed in Google Colab.

---

## 📁 Repository Structure

```
deep-learning-notebooks/
├── 1. Weight Initialization/
├── 2. Transformer/
├── 3. seq2seq/
├── 4. Pretrained Network/
├── 5. Optimizers/
├── 6. LSTM & GRU/
├── 7. CNN/
└── 8. BERT/
```

---

## 📚 Topics Covered

### 1. 🎲 Weight Initialization

Weight initialization is the process of setting the initial values of a neural network's parameters before training begins. It plays a critical role in determining whether a network trains efficiently or suffers from issues like **vanishing gradients** (weights shrink to zero, learning stops) or **exploding gradients** (weights grow uncontrollably). Poor initialization can cause slow convergence or prevent the network from learning altogether.

This section explores the full spectrum of initialization strategies — from naive approaches like **zero initialization** (and why it fails due to symmetry) to **random initialization** using normal and uniform distributions. It then covers principled methods: **Xavier/Glorot initialization**, designed for sigmoid and tanh activations to keep variance stable across layers, and **He/Kaiming initialization**, optimized for ReLU-based networks. Concepts like **variance scaling** are also examined, along with visual analysis of weight distributions across layers and empirical benchmarks comparing how each strategy impacts training loss and convergence speed.

---

### 2. 🤖 Transformer

The Transformer is a deep learning architecture introduced in the landmark 2017 paper *"Attention Is All You Need"*. Unlike RNNs, Transformers process entire sequences in parallel using a mechanism called **self-attention**, which allows every token in a sequence to directly attend to every other token — capturing long-range dependencies far more effectively. This architecture is the foundation of virtually every modern NLP model, including GPT, BERT, and T5.

This section covers the core building blocks of the Transformer: **multi-head attention**, **positional encoding**, **encoder-decoder structure**, and **feed-forward sublayers**. It includes a from-scratch implementation to build deep intuition, alongside a version using popular libraries like HuggingFace for practical comparison. Techniques to extract and visualize **attention weight matrices** are also explored, giving insight into what the model actually "focuses on" during inference.

---

### 3. 🔁 Seq2Seq (Sequence-to-Sequence)

Seq2Seq is a neural architecture designed to map an input sequence to an output sequence of potentially different length — making it the backbone of tasks like **machine translation**, **text summarization**, and **chatbots**. The core idea is an **encoder** that compresses the input into a fixed-size context vector, and a **decoder** that generates the output from it.

This section starts with the vanilla encoder-decoder model built using RNNs and applies it to a real translation task. It then introduces **Bahdanau attention**, a mechanism that allows the decoder to dynamically focus on different parts of the input at each decoding step — solving the bottleneck of a single fixed context vector. The notebooks include a direct performance comparison between the baseline seq2seq model and the attention-augmented version, demonstrating concretely how attention improves alignment and output quality.

---

### 4. 🏗️ Pretrained Networks

Pretrained networks are deep learning models that have already been trained on large datasets (such as ImageNet) and can be **reused for new tasks** through a technique called **transfer learning**. Instead of training a model from scratch — which requires massive data and compute — you leverage the rich feature representations a pretrained model has already learned and adapt them to your specific problem.

This section focuses on **EfficientNet-B0**, a highly efficient convolutional architecture that achieves strong accuracy with fewer parameters by jointly scaling network depth, width, and resolution. The notebooks cover the complete fine-tuning pipeline: loading pretrained weights, **freezing early layers** to preserve learned features, replacing the classification head, applying learning rate scheduling, and evaluating the model on a custom dataset.

---

### 5. ⚙️ Optimizers

Optimizers are algorithms that update a neural network's weights during training to minimize the loss function. The choice of optimizer directly affects how fast the model learns, whether it gets stuck in local minima, and how well it generalizes. At the core, all optimizers are variants of **gradient descent** — the idea of nudging weights in the direction that reduces the loss.

This section covers the full evolution of optimization algorithms. It begins with **batch, stochastic, and mini-batch gradient descent**, explaining the trade-offs between computational efficiency and update stability. It then moves to **SGD with momentum**, which accumulates past gradients to dampen oscillations and accelerate convergence. **RMSProp** introduces adaptive learning rates by scaling updates using a moving average of squared gradients — particularly effective for non-stationary problems. Finally, **Adam (Adaptive Moment Estimation)** and **Nadam** combine momentum and adaptive rates into the most widely used optimizers today. Head-to-head benchmarks across these methods are included to show their practical differences on real training tasks.

---

### 6. 🔄 LSTM & GRU

Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) are specialized recurrent neural network architectures designed to learn from **sequential and time-series data**. Standard RNNs struggle to retain information over long sequences due to vanishing gradients — LSTMs solve this with a gating mechanism that controls what to remember, forget, and output at each timestep. GRUs are a streamlined variant with fewer parameters, often achieving comparable performance with faster training.

This section applies both architectures to **time-series forecasting**, demonstrating how they capture temporal patterns and dependencies in sequential data. It includes a direct comparison of LSTM and GRU across accuracy, training speed, and parameter efficiency — helping build intuition for when to prefer one over the other in practice.

---

### 7. 🖼️ CNN (Convolutional Neural Networks)

Convolutional Neural Networks are the dominant architecture for **computer vision** tasks. They work by applying learnable filters (kernels) across input images to detect local patterns like edges, textures, and shapes — building up increasingly abstract representations as the network deepens. The key operations are **convolution**, **activation**, and **pooling**, which together allow CNNs to be spatially invariant and parameter-efficient.

This section builds CNN intuition from the ground up. It starts with **manual convolution calculations** to internalize what the operation actually does, then applies classic image-processing kernels — **edge detection** (Sobel, Prewitt), **blurring** (Gaussian/average), and **sharpening** — to understand filters concretely. It then scales up to **multi-layer CNN architectures**, with notebooks on visualizing **feature maps** at intermediate layers to see what the network learns, and a complete end-to-end CNN model covering training, evaluation, and result visualization.

---

### 8. 🔤 BERT

BERT (Bidirectional Encoder Representations from Transformers) is a pretrained language model developed by Google that revolutionized NLP. Unlike earlier models that read text left-to-right or right-to-left, BERT is **bidirectional** — it processes the full context of a word from both directions simultaneously, resulting in far richer language understanding. BERT is pretrained on massive text corpora using masked language modeling and next-sentence prediction, then **fine-tuned** on specific downstream tasks.

This section applies BERT to **Named Entity Recognition (NER)** — the task of identifying and classifying entities (people, organizations, locations, dates, etc.) in text. It covers the complete pipeline using HuggingFace Transformers: subword tokenization, handling token-label alignment, fine-tuning the pretrained BERT model on labeled NER data, and evaluating entity-level performance using precision, recall, and F1 score.

---

## 🚀 Getting Started

All notebooks are designed to run on **Google Colab** with zero local setup.

1. Click any `.ipynb` file in this repository
2. At the top of the GitHub preview, click **"Open in Colab"**
3. Run the cells sequentially

> **Tip:** For notebooks requiring GPU (BERT, EfficientNet, LSTM), go to `Runtime → Change runtime type → GPU` in Colab.

---

## 🛠️ Tech Stack

- Python  
- TensorFlow / Keras  
- PyTorch  
- HuggingFace Transformers  
- Google Colab  

---

## 📌 Prerequisites

- Basic Python programming
- Familiarity with NumPy and Matplotlib
- Introductory knowledge of neural networks

---

## 🤝 Contributing

Pull requests are welcome. For significant changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<p align="center">Made with ❤️ for learning Deep Learning, one notebook at a time.</p>

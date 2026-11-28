# Lesson 01 — What Is Artificial Intelligence?

Phase 1 · Lesson 01 · Foundations

## 1. What exactly is Artificial Intelligence?

Let's start with a simple example.

Imagine you build a system that can:

- Identify whether an email is spam.
- Recommend movies based on someone's viewing history.
- Recognize objects in an image.
- Generate a response to a user's question.
- Predict when a Kubernetes node might fail based on historical metrics.

All these systems involve some form of intelligence performed by software.

**Artificial Intelligence (AI)** is the broader field of building computer systems that perform tasks that typically require human-like intelligence.

Examples include reasoning, recognizing patterns, understanding language, making predictions and generating content.

## 2. AI vs ML vs Deep Learning vs Generative AI

This distinction is fundamental. These terms are related, but they are not interchangeable.

![Artificial intelligence, machine learning, deep learning and generative AI shown as nested circles](images/lesson-01-ai-ml-dl-generative-ai.png)

Think of them as overlapping areas:

| Term | Meaning | Example |
|---|---|---|
| AI | Broad field of intelligent computer systems | A system that plans a route |
| Machine Learning (ML) | Systems learn patterns from data | Spam detection |
| Deep Learning (DL) | ML using multi-layer neural networks | Image recognition |
| Generative AI | Models that generate new content | ChatGPT generating text |

The key relationship:

- AI is the broadest category.
- ML is one approach within AI.
- Deep learning is a family of techniques within ML.
- Generative AI describes systems that generate content and is commonly powered by deep learning.

## 3. Traditional programming vs Machine Learning

This is one of the most important concepts in the entire journey.

**Traditional programming**

You write the rules yourself.

![Traditional rule-based programming: input, rules and output](images/lesson-01-traditional-programming.png)

**Input + Rules → Output**

Example: If CPU usage exceeds 90% for five minutes, trigger an alert.

**Machine Learning**

Instead of manually writing every rule, you provide examples. The model learns patterns from those examples.

![Machine learning: training data and learning algorithm produce a trained model](images/lesson-01-machine-learning.png)

**Training data + Learning algorithm → Trained model**

Example: Provide thousands of spam and legitimate emails so a model learns to distinguish them.

This is the fundamental shift:

Traditional programming tells the computer the rules.

Machine learning uses data to learn patterns that can be used to make predictions.

## 4. The three major machine learning paradigms

There are three foundational learning approaches you should recognize.

**A. Supervised learning**

The model learns from labeled examples.

Example dataset:

| Email | Label |
|---|---|
| "You've won a prize!" | Spam |
| "Meeting at 10 AM" | Not spam |
| "Claim your free reward" | Spam |

The model learns the relationship between email content and its label.

Common tasks:
- Classification: predict a category.
- Regression: predict a numerical value.

**B. Unsupervised learning**

The model receives data without predefined labels and tries to discover patterns or structure.

Example: Give a system customer purchase histories and ask it to identify groups of customers with similar behavior.

Common tasks:
- Clustering.
- Anomaly detection.
- Dimensionality reduction.

**C. Reinforcement learning**

An agent learns by interacting with an environment and receiving rewards or penalties.

Example: An agent learns to navigate a game by trying actions and receiving feedback.

![Comparison of supervised, unsupervised and reinforcement learning](images/lesson-01-three-learning-paradigms.png)

## 5. Why should an AI Infrastructure engineer understand this?

Because different AI workloads create different infrastructure requirements.

| Workload | Infrastructure implications |
|---|---|
| Supervised model training | Datasets, compute, storage, training jobs |
| Unsupervised learning | Data processing, compute and experiment tracking |
| Reinforcement learning | Repeated environment interactions and potentially distributed workers |
| Generative AI inference | Model serving, memory, token generation, GPUs and request handling |

For example, deploying a small classification model and deploying an LLM are not the same infrastructure problem.

An LLM may require significant memory for model weights and KV cache, specialized inference serving, token-aware monitoring and request scheduling. We'll study these later in the roadmap.

## 6. What comes next?

Here's the high-level journey we'll eventually understand:

![AI workload lifecycle: data, training, model artifact, inference and production AI platform](images/lesson-01-ai-workload-lifecycle.png)

1. **Data** — Examples used to teach a model.
2. **Training** — The model learns patterns.
3. **Model artifact** — Saved weights and configuration.
4. **Inference** — The model makes predictions or generates output.
5. **Production AI platform** — Deploy, scale, monitor, secure and optimize.

---

## Lesson 01 — Knowledge check

Let's make this interactive. I'll ask one question at a time and explain the reasoning behind the answer.

**Question 1 of 6**

You have a dataset containing 10,000 emails. Every email is already labeled as either `Spam` or `Not Spam`.

You train a model using this dataset so it can classify new emails.

Which learning approach is this?

- A. Supervised learning
- B. Unsupervised learning
- C. Reinforcement learning
- D. Traditional rule-based programming

**Correct answer:** A. Supervised learning.

The emails have labels (`Spam` and `Not Spam`). The model learns from labeled examples, so this is supervised learning.

We'll complete all six questions and then do the practical exercise before marking Lesson 01 reviewed complete.

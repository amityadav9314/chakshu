# Learn ML with Chakshu

Lessons that start from zero and end with you understanding every part of this project.
Each lesson is a script: **read the top comment, run it, read the output, then change numbers and run again.**
Changing things and seeing what breaks is how you actually learn.

```bash
make learn N=01      # runs src/learn/01_*.py
```

| # | Lesson | What you learn |
| --- | --- | --- |
| 01 | `01_images_are_numbers.py` | An image is just a grid of numbers. Everything in computer vision starts here. |
| 02 | `02_learning_from_scratch.py` | What "learning" means: loss, gradient, gradient descent. Pure NumPy, no magic. |
| 03 | `03_neural_net_from_scratch.py` | A neural network and backpropagation, written by hand. |
| 04 | `04_pytorch.py` | The same network in PyTorch: tensors, autograd, GPU. |
| 05 | `05_cnn_shapes.py` | A convolutional network that learns to recognise shapes in images. Train / validation split, overfitting. |
| 06 | `06_detection_boxes.py` | How detection works: boxes, confidence, IoU, NMS, and how precision / recall are measured. |
| 07 | `07_how_chakshu_works.md` | The whole project, step by step, and the bug that made the first training learn nothing. |

Do them in order. Don't rush: one lesson per day, and redo the "Try this" exercises at the bottom of each.

**Full 12–15 month plan (Basic → Intermediate → Advanced, with YouTube playlists for every chapter): [ROADMAP.md](ROADMAP.md).**

---

## 10 projects to learn ML deeply (after these lessons)

Build each one **yourself**, starting simple and making it better. Use tutorials to get unstuck, not to copy.

1. **House price prediction (regression).** Kaggle "House Prices". Clean data, make features, compare linear regression vs gradient boosting (XGBoost). Teaches: data cleaning, features, overfitting, cross-validation — the everyday work of ML.
2. **Handwritten digits from scratch (MNIST).** Write a neural net in NumPy (lesson 03, but bigger), then in PyTorch. Reach 98%+. Teaches: backprop for real, training loops, batching.
3. **Image classifier + transfer learning.** CIFAR-10 with your own CNN, then fine-tune a pretrained ResNet on photos you take yourself (e.g. 3 kinds of objects at home). Teaches: CNNs, augmentation, transfer learning — the most useful trick in practice.
4. **Sentiment analysis (text).** IMDB reviews: bag-of-words → word embeddings → small transformer. Teaches: how text becomes numbers, tokenization, attention.
5. **Build a mini GPT.** Follow Andrej Karpathy's "Let's build GPT" / nanoGPT and train on Shakespeare or Hindi text. Teaches: how ChatGPT-style models really work inside.
6. **Recommender system.** MovieLens dataset: "people who liked X also liked Y" with matrix factorization, then a neural recommender. Teaches: embeddings, what Netflix/Amazon do.
7. **Time-series forecasting.** Predict electricity use or weather. Compare a naive baseline vs gradient boosting vs LSTM. Teaches: why beating a simple baseline is hard, leakage.
8. **Chakshu, properly (this repo).** Collect your own CCTV/webcam frames, label 300–500 of them (Label Studio / CVAT), fine-tune, and measure mAP before vs after. Deploy on the Coral. Teaches: the full real-world loop: data → train → evaluate → deploy.
9. **RAG chatbot over your documents.** Split PDFs into chunks, make embeddings, store in a vector DB, answer questions with an LLM. Teaches: the most common "AI in software" job today.
10. **Game-playing agent (reinforcement learning).** CartPole, then Snake, with DQN. Teaches: learning from rewards instead of labels.

**Bonus (very valuable at work):** take any model above and ship it: FastAPI endpoint, Docker, logging, and a simple dashboard showing how it performs over time.

## Good free resources
- **3Blue1Brown — "Neural Networks"** (YouTube): the best visual intuition.
- **Andrej Karpathy — "Neural Networks: Zero to Hero"** (YouTube): build everything from scratch.
- **fast.ai — Practical Deep Learning for Coders**: top-down, practical.
- **Hands-On Machine Learning (Aurélien Géron)**: the best book for classical ML + deep learning.

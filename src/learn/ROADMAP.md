# Machine Learning Roadmap: Basic → Intermediate → Advanced

A plan to go from zero to a working ML engineer, in about **12–15 months at 1.5–2 hours a day**.
Each chapter has: **what to learn**, **where to learn it** (YouTube first), **what to build**, and a
**"you're done when"** check. Don't move on until you pass the check.

---

## How to use this plan (read this first)

1. **70 / 30 rule.** 70% of your time writing code and building, 30% watching / reading. Watching videos
   feels like learning; it isn't until you type the code yourself and it breaks.
2. **One resource per topic.** Pick one course, finish it. Don't collect 10 playlists. Alternatives are
   listed only in case the first one doesn't click for you.
3. **Watch at 1x, code along, pause often.** Then close the video and rebuild it from memory.
4. **Keep a learning log** (a simple `LOG.md`): date, what you learned, what confused you. Re-read it weekly.
5. **Put everything on GitHub.** Every chapter ends with a project. By the end you'll have 12+ projects.
6. **Math "just in time".** Learn the basics in Part 1, then go deeper only when a model needs it.
7. **Stuck for more than 30 min?** Ask (r/learnmachinelearning, course Discord/Slack, an AI assistant) —
   but make it explain, don't let it write the code for you.

> **Hindi option:** if you learn better in Hindi, **CampusX** (YouTube) is excellent: *"100 Days of Machine
> Learning"* and *"100 Days of Deep Learning"* cover most of Part 1 and Part 2. Use it instead of, or next to,
> the English resources below.

### Timeline at a glance
| Part | Months | Chapters | Outcome |
| --- | --- | --- | --- |
| **1. Basic** | 1–4 | B1–B6 | You can clean data, train and evaluate classic ML models, and explain how they learn |
| **2. Intermediate** | 5–9 | I1–I6 | You can build and train deep learning models (images, text, transformers) in PyTorch |
| **3. Advanced** | 10–15+ | A1–A7 | You can build LLM apps, fine-tune models, and ship ML to production (or edge devices like the Coral) |

---

# PART 1 — BASIC (months 1–4)

Goal: understand **what learning is**, and be fluent with the tools every ML job uses daily.

## B1. Python for data (weeks 1–3)
**Learn:** variables, loops, functions, classes, list/dict comprehensions, files, virtual environments (`uv`),
Git basics, Jupyter notebooks.

**YouTube**
- **Corey Schafer** — Python tutorials (clearest Python teacher on YouTube).
- **freeCodeCamp.org** — "Python for Beginners – Full Course" (one long video).
- Hindi: **CodeWithHarry** — Python tutorial.

**Also:** CS50's Introduction to Programming with Python (free, Harvard).

**Build:** a script that reads a CSV of your monthly expenses and prints totals per category.

**You're done when:** you can write a 50-line script with functions and a class without looking things up constantly.

## B2. NumPy, pandas, matplotlib (weeks 4–6)
**Learn:** arrays, shapes, broadcasting, vectorization (no Python loops); DataFrames, filtering, groupby,
merge, missing values; line/bar/scatter/histogram plots.

**YouTube**
- **Keith Galli** — "Complete Python Pandas Data Science Tutorial".
- **freeCodeCamp.org** — "NumPy Full Course" / "Data Analysis with Python".
- **Corey Schafer** — pandas series.

**Also:** Kaggle Learn — *Pandas* and *Data Visualization* micro-courses (free, in-browser).
**Chakshu:** do `make learn N=01` (images are NumPy arrays).

**Build:** explore a Kaggle dataset (e.g. Titanic, or IPL matches): 10 questions answered with pandas + 5 charts.

**You're done when:** you can answer "average X per group, sorted, top 5" in one line of pandas.

## B3. Math you actually need (weeks 4–10, alongside B2–B4)
**Learn**
- **Linear algebra:** vectors, dot product, matrices, matrix multiply, what a "transformation" is.
- **Calculus:** derivative = slope, chain rule, partial derivatives, gradient.
- **Probability & statistics:** mean, variance, distributions (normal), conditional probability, Bayes' rule,
  sampling, correlation vs causation.

**YouTube (the best part of this whole list)**
- **3Blue1Brown** — *Essence of Linear Algebra* (16 videos) and *Essence of Calculus* (12 videos). Watch both, fully.
- **StatQuest with Josh Starmer** — *Statistics Fundamentals* playlist. Watch the ones on distributions,
  p-values, and "Bam!"s you don't understand yet.
- Deeper linear algebra (optional): **MIT OpenCourseWare — Gilbert Strang, 18.06**.

**Also:** Khan Academy (practice problems); book *Mathematics for Machine Learning* (free PDF, mml-book.github.io).

**You're done when:** you can explain, with a drawing, what a gradient is and why "step against the gradient" lowers the loss.

## B4. How machines learn (weeks 7–9)
**Learn:** supervised vs unsupervised; features & labels; loss functions; **gradient descent**;
linear regression; logistic regression; train / validation / test split; **overfitting vs underfitting**
(bias–variance); regularization (L1/L2).

**YouTube**
- **StatQuest** — *Machine Learning* playlist: linear regression, gradient descent, logistic regression,
  bias & variance, regularization (ridge/lasso), cross-validation.
- **Andrew Ng — Machine Learning Specialization, Course 1** ("Supervised Machine Learning: Regression and
  Classification"). The videos are also on YouTube; on Coursera you can **audit for free** — open the
  *individual course* page (not the specialization), click *Enroll for free*, then the small *Audit* link.
- Hindi: **CampusX — 100 Days of ML** (days on linear/logistic regression, gradient descent).

**Chakshu:** `make learn N=02` — gradient descent from scratch.

**Build:** implement linear regression **and** logistic regression from scratch in NumPy, then compare
with scikit-learn's results on the same data.

**You're done when:** your from-scratch model gives almost the same numbers as scikit-learn.

## B5. Classic ML algorithms with scikit-learn (weeks 10–14)
**Learn:** k-nearest neighbours, decision trees, **random forests**, **gradient boosting (XGBoost / LightGBM)**,
SVM (idea only), k-means clustering, PCA; pipelines; feature engineering (scaling, one-hot encoding,
missing values); **evaluation**: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, cross-validation;
hyperparameter search.

**YouTube**
- **StatQuest** — decision trees, random forests, AdaBoost, **gradient boost (4 parts)**, **XGBoost (4 parts)**,
  k-means, PCA, ROC & AUC. These are the clearest explanations anywhere.
- **codebasics** — *Machine Learning Tutorial Python* (hands-on with scikit-learn).
- **Andrew Ng — ML Specialization, Courses 2 & 3** (decision trees, unsupervised learning, recommenders).
- Hindi: **CampusX — 100 Days of ML** (feature engineering, XGBoost, clustering days).

**Also:** Kaggle Learn — *Intro to ML* and *Intermediate ML*; book **Hands-On Machine Learning (Aurélien Géron)**, Part I.

**Build (main project of Part 1):** Kaggle **House Prices** or **Titanic** end to end: clean → features →
3 models → cross-validation → submit to Kaggle. Write a README explaining what worked and what didn't.

**You're done when:** you can explain why your best model is best, using validation numbers, not feelings.

## B6. Part 1 capstone (weeks 15–16)
Pick a dataset **you care about** (cricket stats, your city's weather, stock prices, a public government dataset)
and do the full loop: question → data → cleaning → model → evaluation → a short report with charts.
Deploy it as a tiny web app with **Streamlit** or **Gradio**.

**Checkpoint for Part 1:** you can explain overfitting, precision vs recall, and gradient descent to a friend without notes.

---

# PART 2 — INTERMEDIATE (months 5–9)

Goal: understand and build **neural networks** — the core of modern AI — for images and text.

## I1. Neural networks from scratch (weeks 17–20)
**Learn:** neurons, layers, activations (ReLU, sigmoid, tanh), forward pass, **backpropagation**,
softmax + cross-entropy, mini-batches, learning rate, initialization.

**YouTube**
- **3Blue1Brown** — *Neural Networks* series (chapters 1–4 first; later chapters cover transformers). Watch first, for intuition.
- **Andrej Karpathy — "Neural Networks: Zero to Hero"** — start with **"The spelled-out intro to neural networks
  and backpropagation: building micrograd"** and the first **makemore** videos. The single best deep learning
  resource on the internet. Code along with every line.
- **Welch Labs** — *Neural Networks Demystified* (visual, short).
- Hindi: **CampusX — 100 Days of Deep Learning** (perceptron → backprop).

**Also:** book *Neural Networks and Deep Learning* by Michael Nielsen (free online) — do the exercises.
**Chakshu:** `make learn N=03`.

**Build:** a NumPy neural network that classifies **MNIST digits** at 97%+ — no PyTorch.

**You're done when:** you can derive backprop for a 2-layer network on paper.

## I2. PyTorch and training well (weeks 21–24)
**Learn:** tensors, autograd, `nn.Module`, `Dataset`/`DataLoader`, the training loop, GPU/MPS,
optimizers (SGD, momentum, **Adam**), learning-rate schedules, dropout, batch norm, weight decay,
early stopping, saving/loading, reproducibility, tracking experiments (TensorBoard or Weights & Biases).

**YouTube**
- **Andrej Karpathy — Zero to Hero**, the rest of the **makemore** series (activations, batchnorm, "becoming a backprop ninja").
- **freeCodeCamp.org — Daniel Bourke, "Learn PyTorch for Deep Learning"** (long, very beginner-friendly; companion site learnpytorch.io).
- **MIT 6.S191 — Introduction to Deep Learning** (new lectures every year; great overview).

**Also:** official PyTorch tutorials ("Learn the Basics"); book **Dive into Deep Learning** (d2l.ai, free, runnable code).
**Chakshu:** `make learn N=04`.

**Build:** rewrite your MNIST network in PyTorch, then run 5 experiments (different optimizers, learning rates,
dropout) and write down what changed. This habit — change one thing, measure — is the real skill.

**You're done when:** you can write a full training loop from memory, with a validation step.

## I3. Computer vision with CNNs (weeks 25–29)
**Learn:** convolutions, pooling, receptive field, classic architectures (LeNet → VGG → **ResNet**),
**data augmentation**, **transfer learning / fine-tuning**, then **object detection** (boxes, IoU, NMS, mAP,
YOLO) and segmentation (U-Net idea), tracking.

**YouTube**
- **Stanford CS231n** (the famous 2017 lectures are on YouTube; slides for the 2025 edition are on cs231n.stanford.edu). The best CV course. Do the assignments if you can.
- **fast.ai — Practical Deep Learning for Coders, Part 1** (top-down: you train a strong image model in lesson 1).
- **Jia-Bin Huang** — short, beautifully visual explanations of vision papers.
- Hindi: **CampusX — 100 Days of Deep Learning** (CNN section).

**Chakshu:** `make learn N=05`, `N=06`, read lesson 07 — then this whole repo is your project.

**Build (main project of Part 2):** **Chakshu, properly.** Record your own camera footage, label 300–500 frames
(Label Studio or CVAT), fine-tune YOLO, compare mAP50 before vs after, and deploy it (`make guard`).

**You're done when:** you can read a `results.csv` from YOLO training and tell whether it's learning, overfitting, or broken.

## I4. Sequences: text & time series (weeks 30–32)
**Learn:** tokenization, word embeddings (word2vec idea), RNN, LSTM, GRU, sequence-to-sequence,
why RNNs struggle with long sequences (vanishing gradients), time-series basics (lag features, leakage, baselines).

**YouTube**
- **StatQuest** — RNN, LSTM, word embedding, seq2seq, attention videos (in order).
- **Andrej Karpathy — makemore** (character-level language models — you already started these).
- **Stanford CS224N — NLP with Deep Learning** (YouTube; watch the first 6–8 lectures).

**Build:** (a) sentiment classifier on IMDB reviews — bag-of-words baseline, then an LSTM;
(b) forecast something (electricity use / temperature) and **beat a naive "same as yesterday" baseline**.

**You're done when:** you can explain why your LSTM did or didn't beat the simple baseline.

## I5. Attention and transformers (weeks 33–36)
**Learn:** attention, self-attention, multi-head attention, positional encoding, the transformer block,
encoder vs decoder (BERT vs GPT), pretraining vs fine-tuning, tokenizers (BPE).

**YouTube**
- **3Blue1Brown** — *Neural Networks* chapters on **transformers** and **attention** (visual intuition first).
- **Andrej Karpathy — "Let's build GPT: from scratch, in code, spelled out"** and **"Let's build the GPT Tokenizer"**. Build it.
- **StatQuest** — "Transformer Neural Networks, clearly explained", "Decoder-only transformers".
- **Umar Jamil** — "Attention is all you need (Transformer) — model explanation" and coding a transformer from scratch.

**Also:** Jay Alammar's blog, *The Illustrated Transformer* (the classic diagrams).

**Build:** your own mini-GPT trained on Shakespeare, **then on Hindi or Hinglish text**. Generate samples.

**You're done when:** you can draw a transformer block from memory and explain what Q, K, V are.

## I6. Part 2 capstone (weeks 37–39)
Pick **one**: an image classifier for a real problem (plant disease, Indian food, vehicle types) with transfer
learning and a Gradio demo; **or** a fine-tuned text classifier (spam / sentiment in Hinglish) with a Hugging Face model.
Write it up like a small paper: problem, data, baseline, model, results, what failed.

**Checkpoint for Part 2:** you can take a new dataset and get a reasonable deep learning model training in PyTorch in a day.

---

# PART 3 — ADVANCED (months 10–15+)

Goal: work with **LLMs and modern AI**, and **ship ML to production**. Pick 2–3 chapters that match your
career direction; do A6 regardless.

## A1. LLMs from the inside (4–6 weeks)
**Learn:** pretraining at scale, scaling laws, GPT-2/Llama architecture details (RoPE, RMSNorm, KV cache),
mixture of experts, efficient training (mixed precision, gradient accumulation), inference, evaluation.

**YouTube**
- **Andrej Karpathy — "Let's reproduce GPT-2 (124M)"** (4 hours; the capstone of Zero to Hero),
  and "Deep Dive into LLMs like ChatGPT" (general but excellent).
- **Sebastian Raschka — "Build an LLM from Scratch"** (free 48-part live-coding playlist following his book).
- **Stanford CS336 — Language Modeling from Scratch** (Spring 2026 lectures on YouTube; cs336.stanford.edu).
  The deepest course available: tokenization, GPUs, kernels, parallelism, scaling laws, data, RLHF.
- **Umar Jamil** — Llama from scratch, Flash Attention, Mamba, DPO/RLHF deep dives.

**Build:** reproduce GPT-2 small following Karpathy (on a rented GPU or your RX 7800 XT), or implement
Raschka's book end-to-end including fine-tuning.

## A2. Using and fine-tuning LLMs (3–4 weeks)
**Learn:** prompting, embeddings, Hugging Face `transformers`, **fine-tuning with LoRA / QLoRA**,
instruction tuning (SFT), preference tuning (DPO) at a high level, quantization (int8/int4, GGUF), running
models locally (Ollama / llama.cpp).

**Resources**
- **Hugging Face LLM Course** (free, huggingface.co/learn) — chapters 1–4, then the fine-tuning chapters.
- **Hugging Face "smol course"** — post-training small models.
- **DeepLearning.AI short courses** (free, 1–2 hours each) — fine-tuning, quantization.
- YouTube: **Sebastian Raschka** (finetuning videos), **Umar Jamil** (LoRA / quantization explained).

**Build:** fine-tune a small open model (1–3B) with LoRA on a dataset you create (e.g. your company's FAQ style), and compare before/after on 50 test questions.

## A3. RAG and AI agents — "AI in software" (3–4 weeks)
**Learn:** chunking, embeddings, vector databases, retrieval + reranking, **RAG** evaluation, tool calling,
agents, **MCP (Model Context Protocol)**, guardrails, cost/latency.

**Resources**
- **Hugging Face Agents Course** (free, with certificate) — smolagents, LangGraph, LlamaIndex.
- **Hugging Face MCP Course**.
- **DeepLearning.AI short courses** on RAG, agents, and evaluation.
- YouTube: **freeCodeCamp.org** (full RAG courses), **Krish Naik** (practical GenAI projects; Hindi/English).

**Build:** a chatbot over your own PDFs/notes with citations, plus an evaluation set of 30 questions to measure it. This is the most in-demand practical AI skill in 2026.

## A4. Advanced computer vision (3–4 weeks) — the Chakshu direction
**Learn:** modern detectors (YOLO family, DETR), segmentation (SAM), multi-object tracking (ByteTrack, re-ID),
vision transformers (ViT), CLIP & vision-language models, **edge deployment** (quantization, TFLite, ONNX,
Edge TPU, TensorRT), dataset labelling strategy, active learning.

**Resources**
- **CS231n** later lectures (detection, segmentation, generative models, vision-language).
- **Hugging Face Community Computer Vision Course**.
- Ultralytics docs (training tips, export guides incl. Coral Edge TPU).
- YouTube: **Umar Jamil** — "Vision Language Model from scratch"; **Jia-Bin Huang**; **Roboflow** (practical CV tutorials).

**Build:** make Chakshu production-grade: night/IR footage fine-tuning, person re-identification across 2 cameras,
FPS benchmarks on CPU vs Coral, and a small dashboard of alarm events.

## A5. Generative models & reinforcement learning (optional, 4–6 weeks)
**Learn:** autoencoders, VAEs, GANs, **diffusion models**; RL basics (MDPs, Q-learning, policy gradients, PPO),
RL for LLMs (RLHF, RL with verifiable rewards).

**Resources**
- **Hugging Face Diffusion Course** and **Deep RL Course** (free).
- YouTube: **David Silver — RL course (DeepMind/UCL)**, the classic; **Welch Labs** (visual RL & diffusion explainers);
  **Umar Jamil** — Stable Diffusion from scratch.
- **Spinning Up in Deep RL** (OpenAI, free site).

**Build:** a DQN agent that learns Snake/CartPole; a tiny diffusion model that generates MNIST digits.

## A6. MLOps — shipping ML to production (4–6 weeks, do this one)
**Learn:** packaging models, REST APIs (FastAPI), Docker, CI/CD, experiment tracking (MLflow / W&B),
model registry, data & model versioning (DVC), monitoring & data drift, batch vs real-time serving,
cloud basics (one of AWS / GCP / Azure), cost.

**Resources**
- **DataTalksClub — ML Zoomcamp** (free, 4 months; the 2026 cohort started 14 Sept 2026, self-paced anytime).
- **DataTalksClub — MLOps Zoomcamp** (free, self-paced; 9 weeks).
- **Made With ML** by Goku Mohandas (free site: design → develop → deploy → iterate).
- Book: **Designing Machine Learning Systems — Chip Huyen**.
- YouTube: **DataTalksClub** channel (all course lectures), **ByteByteGo** (system design context).

**Build:** take your best model (Chakshu or the Part 1 capstone) and give it: a FastAPI endpoint, a Dockerfile,
GitHub Actions tests, MLflow tracking, and a simple drift/accuracy monitor.

## A7. Reading papers & staying current (ongoing)
**Learn to read a paper in 3 passes:** abstract + figures → method → details/experiments.
Start with the classics: *ImageNet (AlexNet)*, *ResNet*, *Attention Is All You Need*, *BERT*, *GPT-2/3*,
*YOLO*, *CLIP*, *DDPM (diffusion)*, *LoRA*, *InstructGPT (RLHF)*.

**YouTube**
- **Yannic Kilcher** — paper walkthroughs.
- **Two Minute Papers** — quick overviews (for curiosity, not depth).
- **Sebastian Raschka** — model architecture comparisons ("what changed between generations").
- **Andrej Karpathy** — occasional long talks on where LLMs are going.

**Also:** Papers With Code / arXiv, Sebastian Raschka's newsletter *Ahead of AI*, Lil'Log (Lilian Weng's blog) for deep topic surveys.

**Habit:** one paper per week; implement one paper per month (small ones: ResNet block, LoRA, DDPM).

---

## YouTube channels — the short list

| Channel | Best for | Level |
| --- | --- | --- |
| **3Blue1Brown** | Math intuition, neural nets, transformers (visual) | Basic → Intermediate |
| **StatQuest with Josh Starmer** | Statistics and every classic ML algorithm, clearly | Basic → Intermediate |
| **Andrej Karpathy** | Building neural nets & GPT from scratch in code | Intermediate → Advanced |
| **CampusX** (Hindi) | Full ML + deep learning courses, 100-days format | Basic → Intermediate |
| **codebasics** | Hands-on ML with Python / scikit-learn | Basic |
| **Corey Schafer** | Python | Basic |
| **freeCodeCamp.org** | Long full courses (Python, PyTorch, RAG) | All |
| **Welch Labs** | Visual deep dives (backprop, why things work) | Intermediate |
| **Sebastian Raschka** | Building & understanding LLMs | Advanced |
| **Umar Jamil** | Deepest from-scratch implementations (transformer, Llama, diffusion, Flash Attention) | Advanced |
| **Stanford Online** | CS229, CS231n, CS224N, CS336 lectures | Intermediate → Advanced |
| **MIT OpenCourseWare / 6.S191** | Linear algebra (Strang), yearly deep learning intro | Basic → Intermediate |
| **DataTalksClub** | ML engineering & MLOps courses | Advanced |
| **Krish Naik** | Practical projects, GenAI apps, interview prep | Intermediate |
| **Yannic Kilcher** | Paper walkthroughs | Advanced |

## Books (pick one per part)
- **Basic:** *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow / PyTorch* — Aurélien Géron.
- **Intermediate:** *Dive into Deep Learning* (d2l.ai, free) or *Understanding Deep Learning* — Simon Prince (free PDF, udlbook).
- **Advanced:** *Build a Large Language Model (From Scratch)* — Sebastian Raschka; *Designing Machine Learning Systems* — Chip Huyen.
- **Reference (heavy):** *Deep Learning* — Goodfellow, Bengio, Courville (free online).

## Weekly routine (example, ~10–12 hours/week)
| Day | What |
| --- | --- |
| Mon–Thu (1.5 h) | 30 min video/reading → 60 min coding what you just learned |
| Fri (1 h) | Review your `LOG.md`, redo one exercise from memory |
| Sat (3 h) | Project work (the chapter's "Build") |
| Sun (1 h) | Rest, or one fun video (Two Minute Papers / 3Blue1Brown) |

## Common traps
- **Tutorial hell:** watching course after course without building. Fix: never start a new video until you've built something from the last one.
- **Math paralysis:** trying to finish all the math before any ML. Fix: B3 alongside B2–B4, then math on demand.
- **Chasing the newest model:** fundamentals (Part 1–2) don't change; the latest model does every month.
- **Trusting "training finished":** always look at the metrics and the predictions. (See lesson 07: Chakshu's first training silently learned nothing.)
- **No baseline:** always compare with the simplest possible model first.

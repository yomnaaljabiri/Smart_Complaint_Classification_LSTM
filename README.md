# Smart Citizen Complaint Classification System

A deep learning project for the **Deep Learning & Neural Networks** course.
An **LSTM** neural network reads a citizen complaint written in English and sorts it into one of five public-service categories:

| Category | Example |
|---|---|
| Road Damage | "There is a huge pothole on the main road near my house." |
| Streetlight Fault | "The street lamp outside our building has not worked for a week." |
| Water Leakage | "Water is leaking from a broken pipe on the sidewalk." |
| Drainage Blockage | "The sewer drain is clogged and the street is flooding." |
| Garbage | "Nobody has collected the trash bins in our neighborhood for days." |

**Team:** Khaled Amireh (202311432) · Yomna Al-jabiri (202310848)

---

## Problem

Municipalities receive many written complaints, and sorting them by hand is slow and delays sending each complaint to the right service team. This project automates the first step: predicting the complaint's category from its text. It does not decide priority or resolution.

## Dataset

- File: `complaints.csv`, with **5,195 rows** and 3 columns:
  - `complaint_text`: the complaint
  - `category`: the label (5 classes, roughly balanced, about 1,000 to 1,080 rows each)
  - `group_id`: near-duplicate complaints built from the same template, for example the same sentence with only the location changed, share one group id
- Built from the public *Civic Complaint Classification* dataset on GitHub (45,000 rows, mostly repeated) after deduplication, plus additional complaints collected by the team.

## Approach

```
Complaint text → Cleaning → TextVectorization → Embedding(64) → LSTM(64) → Dropout(0.3) → Dense(5, Softmax) → Category
```

1. **Cleaning:** lowercase the text, replace `_` with a space, remove symbols, drop entries with fewer than 2 words, and remove duplicates. The cleaned dataset has **5,179 rows**.
2. **Leak-free split (70 / 15 / 15):** we use `GroupShuffleSplit` on `group_id`, so near-identical complaints never appear in both training and testing.
3. **NLP preprocessing:** Keras `TextVectorization` handles tokenization, the vocabulary (learned from the training set only) and padding to a fixed sequence length.
4. **Baseline:** TF-IDF with Logistic Regression, used for comparison.
5. **LSTM training:** Adam optimizer, sparse categorical cross-entropy loss, EarlyStopping and ReduceLROnPlateau.
6. **Evaluation:** accuracy, per-class precision, recall and F1, macro F1, a confusion matrix, and error analysis.
7. **Demo:** a Gradio web interface where you type a complaint and see the predicted category with each class's probability.

## Results (test set, 813 unseen complaints)

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.994 | 0.994 |
| **LSTM** | **0.993** | **0.993** |

Results may differ slightly between runs and hardware.

- The few errors are short, code-like entries such as `Empty_cart` and `Flooding On_street`, which carry little context.
- The baseline scores close to the LSTM because many complaints follow fixed templates with clear keywords. Real complaints, with typos, mixed topics or informal language, are likely to be harder.

## How to Run (Google Colab)

1. Open [Google Colab](https://colab.research.google.com) and choose **File → Upload notebook**, then select `Smart_Complaint_Classification_LSTM.ipynb`.
2. Choose **Runtime → Run all**.
3. Upload `complaints.csv` when prompted.
4. At the end, open the Gradio link to use the demo.

Training takes about 1 to 2 minutes on a CPU. A GPU is optional.

### Run locally (optional)

```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn gradio jupyter
jupyter notebook Smart_Complaint_Classification_LSTM.ipynb
```

Put `complaints.csv` in the same folder as the notebook.

## Project Files

```
├── Smart_Complaint_Classification_LSTM.ipynb   # full project: data → cleaning → NLP → training → evaluation → demo
├── complaints.csv                              # dataset
├── README.md
└── (generated after running)
    ├── complaint_lstm.keras                    # trained model (accepts raw text)
    └── class_names.csv                         # label order
```

## Using the Saved Model

```python
import keras, tensorflow as tf
model = keras.models.load_model("complaint_lstm.keras")
classes = ["Drainage Blockage", "Garbage", "Road Damage", "Streetlight Fault", "Water Leakage"]
probs = model.predict(tf.constant([["the street light near my house is broken"]]))
print(classes[probs.argmax()])
```

Apply the notebook's `clean_text()` function to the input first, so it matches the training format.

## Tools

Python · TensorFlow / Keras · Pandas · NumPy · scikit-learn · Matplotlib / Seaborn · Gradio · Google Colab

## Limitations & Future Work

- The data is largely template-based, so the model needs testing on real citizen complaints.
- English only. Arabic support would make it more useful locally.
- Possible next steps: a Bidirectional LSTM or a pretrained transformer, more real-world data, and predicting complaint priority.

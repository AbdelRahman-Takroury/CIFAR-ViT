# Prompts — Copy & Paste Into Any AI Coding Tool

Copy one prompt at a time. Start a fresh chat whenever a conversation gets long—your rules, spec, and plan live in files so nothing is lost.

---

## 1. Review the Spec (Before Writing Any Code)

```
Use the spec-review skill on docs/spec.md. Do not write any code yet.
```

---

## 2. Build One Task at a Time (Milestone 2, 3, or 4)

```
Use the one-task skill to do Task 2.1 only from docs/plan.md. Remember rule 4 and rule 9 in AGENTS.md: keep it beginner-friendly with tensor shape comments, tell me how to test it, and ask me one quick question to check my understanding.
```

*(Next time, run the exact same prompt for `Task 2.2`, `Task 2.3`, etc. Never type "do all remaining tasks at once".)*

---

## 3. Understand Everything & Prepare for Discussion / Viva

Explain a specific file or class in plain words:

```
Use the explain skill on src/vit.py. Walk me through every class step by step in plain English, trace the exact tensor shapes from a (B, 3, 32, 32) image to 100 class scores, and quiz me with two viva questions Dr. Eman Omar might ask.
```

Explain a concept you feel unsure about:

```
Explain [Multi-Head Self-Attention / Positional Encoding / Locality Self-Attention / Sequence Pooling] to me as a beginner using a concrete 32x32 CIFAR-100 photo example, then connect your explanation directly to the exact lines in our code.
```

---

## 4. When Something Breaks or Accuracy Looks Wrong

```
Something is broken: [paste the error or describe the symptom]. Use the debug skill. Explain the root cause in one plain sentence before changing any file.
```

If the AI wrote overly complex or black-box code:

```
Undo that. Follow rule 3 and rule 4 in AGENTS.md: no black-box shortcuts, change only what this task needs, and comment every tensor shape change in plain words.
```

---

## 5. Package for Free Google Colab / Kaggle GPU (Milestone 3)

```
Use the colab-notebook skill to build notebooks/train_cifar100_vit.ipynb from our tested src/ files so we can run GPU experiments cleanly on Google Colab or Kaggle.
```

---

## 6. Run All Checks Before Submitting a Milestone

```
Use the ship-check skill. Run python check.py and go through every item in CHECKS.md, reporting PASS or FAIL. Do not fix anything until you show me the report.
```

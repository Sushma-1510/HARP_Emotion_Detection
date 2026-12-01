# AcadEmo-Text annotation guideline (v1)

**Task:** read one student message and choose the ONE emotion the student most clearly expresses about their learning. Work alone; do not discuss items with other annotators.

| Label | Choose it when the student… | Example |
|---|---|---|
| **Bored** | finds the material too easy, repetitive, slow, dull or pointless | "We've done this same example three lectures in a row." |
| **Confident** | feels they understand, succeeded or can do it | "Finally got recursion, solved all five problems." |
| **Confused** | does not understand something; is lost or unsure what something means | "I don't get why the pointer changes here." |
| **Curious** | wants to know more, explore, or understand how or why something works | "How does the compiler actually do this?" |
| **Frustrated** | is annoyed, stuck, repeatedly failing, or angry at the task | "Tried for 3 hours and it still throws the same error." |
| **Anxious** | is worried or stressed about performance, exams, grades or deadlines | "Exam is tomorrow and I'm panicking, I'll fail." |
| **Neutral** | expresses no clear emotion (a plain question or statement) | "What is the time complexity of merge sort?" |

## Decision rules
1. **Not understanding → Confused. Being stuck or annoyed → Frustrated.** If both appear, choose the one the student emphasises most. "I don't get it" alone is Confused; "I don't get it and I'm sick of this" is Frustrated.
2. **Worry about the future (exam, grade, deadline) → Anxious**, even if confusion is also mentioned.
3. **A question asked out of interest → Curious. A question with no emotional cue → Neutral.**
4. **Sarcasm:** label the real feeling ("Oh great, another 50-page reading 🙄" → Bored or Frustrated by context).
5. **Emojis count as evidence.**
6. **If you are genuinely unsure,** still choose your best guess, and tick `unsure`.
7. **Safety:** if a message suggests self-harm or crisis, label it `SAFETY` and tell the project lead the same day. Do not label an emotion.

## Output columns
`text, ann_<your_id>, unsure (0/1), comment`

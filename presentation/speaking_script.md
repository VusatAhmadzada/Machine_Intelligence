# Speaking script (target 9 minutes)

Speakers:
- **Dilara:** slides 1-4, about 3:00.
- **Habib:** slides 5-7, about 2:45.
- **Vusat:** slides 8-11 and the demo, about 3:15.

Speak at a normal pace. The script is about 1,150 words. Lines in *italics* say what to show on screen.

**Before recording, have these ready:**
- the slides (`presentation/slides.pptx`) in presenter view;
- a Terminal in the project folder with the environment active (`source .venv/bin/activate`);
- the Streamlit app already running in a browser tab (`streamlit run app/streamlit_app.py`), so there is no waiting during the demo.

---

## Slide 1 - Title · Dilara · 0:20

*Title slide.*

Hi, we are Group 3. I'm Dilara, and with me are Habib and Vusat. Our project is about recognising emotion from speech in Azerbaijani and English. In the next nine minutes we'll show what we built, what worked, and, just as important, what didn't.

## Slide 2 - Two questions · Dilara · 0:45

*Point to the two question cards.*

Most speech emotion research uses English, and mostly acted recordings. For Azerbaijani there is no public emotion dataset at all. We started from customer-service calls in Azerbaijan, where people often switch between the two languages. We had no labelled call recordings, so we narrowed the project to two questions we could actually answer with data.

First: how well do standard models recognise four emotions, neutral, happy, sad and angry, when the speaker or the film is new to the model? Second: does a model trained on one language work on the other? We also look at noise and computing cost, because a real system would face both.

## Slide 3 - Data · Dilara · 0:55

*Point to the bar chart, then the text on the right.*

For English we used RAVDESS: 24 professional actors and 671 clips in our four classes. Every actor says the same two sentences, so it's clean, acted speech.

For Azerbaijani we have 441 clips from 14 films. We annotated 45 ourselves from the film *Qaynana*. The other 396 come from annotations made at ADA University by Mammadli and colleagues. We use them with their permission, and because of that permission, their audio and labels stay private and are not in our public repository. One detail turned out to be very important: these clips have no speaker IDs. We don't know who is speaking.

## Slide 4 - Checking the data · Dilara · 1:00

*Left: the four checks. Right: the fold diagram.*

Before training anything, we checked the data, and this changed how we evaluate. We found a duplicated file in RAVDESS. We also found that an earlier version of our own pipeline put the same speaker in both the training and the test set, which would have inflated the results, so we fixed that. For the ADA clips, we checked that every label matches the original exports and that every clip's length matches its annotation to within a millisecond, so we know each file really belongs to its label. We also removed four almost silent clips.

Because we don't know the speakers, we hold out one whole film at a time, as in this diagram. It's strict, but it's the only way to be sure no test speaker was seen during training. For English we hold out whole actors. Habib will now explain the models.

## Slide 5 - Methods · Habib · 0:50

*Follow the two routes from left to right.*

Thanks, Dilara. All audio is first converted to 16 kilohertz mono and trimmed. Then there are two routes.

In the top route we compute hand-crafted features: MFCCs, which describe the shape of the spectrum, and prosody, meaning pitch, energy and speaking rate. These go into three classical models: logistic regression, an SVM and a random forest.

In the bottom route, a small CNN learns directly from log-Mel spectrograms. We kept it small on purpose, only 61 thousand parameters, because with a few hundred clips per language a big network would mostly memorise voices. We report macro-F1, so every emotion counts equally, and every result has a confidence interval over speakers or films.

## Slide 6 - English results · Habib · 0:50

*Point to the bars, then the three numbers on the right.*

On English, the three classical models all reach about 0.63 to 0.64 macro-F1, far above the majority baseline of 0.11. The differences between them are inside the confidence intervals, so we can't honestly name a winner. The CNN is a bit lower, at 0.57.

Angry is the easiest emotion. Neutral is the hardest, and it's mostly confused with sad. That makes sense, because both are calm and low in energy. Our learning curves also show that English performance levels off at around 80 clips per class.

## Slide 7 - Azerbaijani results · Habib · 1:05

*Point to the chart, then the two pitch bars.*

Azerbaijani is a different story. On a film the model hasn't seen, the best result is 0.32, and random guessing gives 0.25. So, honestly, it is only slightly better than guessing.

We wanted to understand why, so we looked at the features themselves. In RAVDESS, the average pitch of the four emotions spreads over about six semitones. In the film clips the spread is less than two. In film audio, the emotions simply don't sound as different: there's background music, the sound is mixed and levelled, and each label comes from one person who probably also used the scene's context. An earlier pilot, tested inside a single film, gave 0.57, but that was optimistic, because training and test shared the same recording. Vusat will now show what happens across languages.

## Slide 8 - Cross-language · Vusat · 0:55

*Left panel: tested on Azerbaijani. Right panel: tested on English.*

Thanks, Habib. On the left, the models are tested on Azerbaijani; on the right, on English. If we train on English and test on Azerbaijani directly, we fall to guessing level: the models call almost 80 percent of the film clips "sad".

But if we standardise each corpus separately, which uses no labels at all, English to Azerbaijani rises to 0.32, the same as training on Azerbaijani itself, and Azerbaijani to English rises to 0.44. So most of the gap comes from differences between the two corpora, like recording, mixing and acting style, and not only from the language. Training on both languages gives our best Azerbaijani result, 0.34, but it makes English slightly worse for the linear models.

## Slide 9 - Robustness and cost · Vusat · 0:40

*Point to the white-noise panel, then the three numbers.*

We also tested noise and cost. With white noise at 20 decibels, the SVM collapses to 0.11, while the CNN keeps about 0.5. Film background noise does less damage. On cost, every model runs more than 30 times faster than real time on a normal CPU. The CNN needs about four milliseconds per clip, and the logistic regression model is only nine kilobytes.

## Slide 10 - Demo · Vusat · 1:20

*Switch to the browser with the app (already started with `streamlit run app/streamlit_app.py`).*

Now a short demo. The app was started with one command, `streamlit run app/streamlit_app.py`.

*Sidebar: main model `bilingual4_svm`. Main area: select "Use an example", choose "azerbaijani mehelle 2003 excerpt 16m30s". Wait for the results.*

For Azerbaijani we use the bilingual SVM. This is a one-minute excerpt from the film *Məhəllə*, which was never used for training. The app splits the audio into speech segments, predicts emotion probabilities for each one, and shows the overall result and this timeline. The excerpt has no labels, so we can't say whether it's right, and after what we just showed you, we'd treat it as a rough indication only.

*Sidebar: switch the main model to `english4_svm`. Choose the example "english ravdess actor03 angry".*

Now an English clip with the English model. It predicts angry. To be fair, this actor was part of the training data, so this shows that the pipeline works, not how accurate it is.

*Switch back to the slides.*

## Slide 11 - What we learned · Vusat · 0:35

*Conclusion slide.*

To sum up: on clean English acted speech, simple features and models work reasonably well and are very cheap. On real Azerbaijani film audio, every model is close to chance, and the gap is mostly about the data, not only the language. Our main limitations are acted speech, one annotator per Azerbaijani clip, and no speaker IDs. The next step would be a second annotation to measure how reliable the labels are. We used Claude as a coding and writing assistant, and we ran and checked all experiments ourselves. Thank you.

---

## Demo commands

Run these in Terminal, in the project folder:

```bash
source .venv/bin/activate
streamlit run app/streamlit_app.py           # opens http://localhost:8501
```

Backup if the browser shows nothing: open http://localhost:8501 by hand. If port 8501 is busy:

```bash
streamlit run app/streamlit_app.py --server.port 8502
```

## Recording, uploading and linking the video

1. **Rehearse once with a timer.** If you run over 9:30, shorten the slide 7 and slide 8 explanations rather than speaking faster.
2. **Record in Zoom.** One person starts a meeting and selects **Record to this computer**. Each speaker shares the slides while speaking (presenter view off, slideshow on). Vusat shares the whole screen for the demo. Cameras on are optional.
   Alternative: macOS screen recording (Cmd+Shift+5 → Record Entire Screen, microphone on in Options) on one computer, with all three speakers in the same room.
3. **Check the file.** It must be under 10:00. Trim the start and end in QuickTime Player (Edit → Trim) if needed.
4. **Upload:**
   - **YouTube:** Create → Upload video → visibility **Unlisted**.
   - **Google Drive:** upload the file, then Share → General access → **Anyone with the link** → Viewer.
   Copy the link.
5. **Add the link to the README.** Replace the two placeholder lines in `README.md`: "**link will be added here after upload**" near the top, and "_to be added after upload_" under "Recorded presentation". Then run:

```bash
git add README.md
git commit -m "Add recorded presentation link"
git push
```

6. Open the repository page on GitHub and click the link to check that it plays when you are not logged in (use a private browser window).

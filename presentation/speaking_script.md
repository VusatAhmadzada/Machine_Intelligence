# Recorded presentation: script and recording plan

Total: about 9:40, with a 10-minute limit.

| Speaker | Slides | Time |
|---|---|---|
| Dilara | 1-4: question, data, evaluation design | about 3:00 |
| Habib | 5-7: methods, English results, Azerbaijani results | about 3:00 |
| Vusat | 8-12: cross-language results, cost, live demo, conclusion, thank you | about 3:00 |

Lines in *italics* tell you what to show on screen. Everything else is spoken. The
numbers come from `results/`. If you rerun the experiments and a number changes,
`python src/verify_deliverables.py` lists the sentences that need updating.

---

## Part A: recording setup (10 minutes before recording)

On the computer that will share the screen:

1. Open Terminal and start the app (keep this window open during the recording):

   ```bash
   cd ~/Documents/Machine_Intelligence
   source .venv/bin/activate
   streamlit run app/streamlit_app.py
   ```

   A browser tab opens at http://localhost:8501.
2. Prepare the app so the demo does not wait. Run each example once:
   - **Azerbaijani:** choose *Use an example*, then *azerbaijani mehelle 2003 excerpt 16m30s*, with the main model `bilingual4_svm`.
   - **English:** choose *english ravdess actor03 angry* with the main model `english4_svm`.

   Then switch back to *bilingual4_svm* and the Azerbaijani example.
3. Open `presentation/slides.pptx` in PowerPoint or Keynote and start the slideshow on slide 1.
4. In Zoom, start a meeting with all three of you, choose **Record → Record to this computer**, and share the slideshow window. For the demo, Vusat switches the share to the browser window.

---

## Slide 1 - Title · Dilara · 0:20

*Title slide.*

Hello, we are Group 3. I'm Dilara, and with me are Habib and Vusat. Our project is about recognising emotion from speech in two languages, English and Azerbaijani. We'll show what we built, what worked, and what didn't.

## Slide 2 - Research questions · Dilara · 0:45

*Point to the two question cards.*

Most speech emotion research uses English, and mostly acted recordings. Azerbaijani has no public emotion dataset. We started from customer-service calls in Azerbaijan, where people often switch between the two languages.

So we asked two questions. First, how well do classical models and a deep-learning model recognise four emotions, neutral, happy, sad and angry, in each language, when the speaker or the film is new to the model? Second, how well do these models transfer between the languages, in both directions, and does training on both languages help?

## Slide 3 - Data · Dilara · 0:55

*Point to the bar chart, then the two blocks of text.*

For English we used RAVDESS: 24 professional actors and 671 clips in our four emotions. It is clean, acted speech; every actor says the same two sentences.

For Azerbaijani we have 441 clips of film dialogue from 14 films. We annotated 45 ourselves from the film *Qaynana*. The other 396 come from annotations made at ADA University by Mammadli and colleagues. We use them with their permission, and that permission does not cover publishing them, so they stay out of our public repository. One detail shaped our whole design: these clips have no speaker IDs.

## Slide 4 - Checking the data · Dilara · 1:00

*Left: the four checks. Right: the fold diagram.*

Before training, we checked the data, and this changed how we evaluate. We removed a duplicated RAVDESS file. We found that an earlier version of our pipeline put the same speaker in both training and test sets, and we fixed it. For the Azerbaijani clips, every label matches the original annotation files, and every clip's length matches its annotation to within a millisecond, so each file really belongs to its label. We also removed four almost silent clips.

For evaluation, test speakers must always be new. In English we hold out whole actors. In Azerbaijani we don't know the speakers, so we hold out one whole film at a time, as in this diagram. Habib will explain the models.

## Slide 5 - Methods · Habib · 0:55

*Follow the two routes from left to right.*

Thanks, Dilara. The same pipeline runs for both languages. Audio is converted to 16 kilohertz mono and trimmed. Then there are two routes.

On top, hand-crafted features: MFCCs, which describe the shape of the spectrum, and prosody, meaning pitch, energy and speaking rate. These go into three classical models: logistic regression, an SVM and a random forest.

Below, a small convolutional network learns directly from log-Mel spectrograms. We kept it small, 61 thousand parameters, because with a few hundred clips per language a large network would mostly memorise voices. Our main metric is macro-F1, so every emotion counts equally, and each result has a confidence interval over actors or films. Hyperparameters are tuned only inside the training folds, so the test data is never used for tuning.

## Slide 6 - English results · Habib · 0:50

*Point to the bars, then the three facts on the right.*

On English, the three classical models reach 0.63 to 0.64 macro-F1, far above the majority baseline of 0.11. Their confidence intervals overlap, so there is no clear winner. The CNN is lower, at 0.57.

Angry is the easiest emotion. Neutral is the hardest, and it is mostly confused with sad, which makes sense, because both are calm and low in energy. Our learning curves show that English performance levels off at about 80 clips per class.

## Slide 7 - Azerbaijani results · Habib · 1:05

*Point to the chart, then the two pitch bars.*

For Azerbaijani, the same models are tested on films they have never seen. The best result is 0.315, from the random forest. Uniform guessing gives 0.25, so the models are only slightly better than chance.

To understand why, we compared the features. In RAVDESS, the average pitch of the four emotions spreads over about six semitones. In the film clips it spreads over less than two. The emotions simply sound much less different in this film audio. Possible reasons are background music, the way films are mixed, and labels that come from a single annotator. An earlier pilot, tested inside one film, gave 0.57, but that was optimistic, because training and test shared the same recording. Vusat will now compare the two languages directly.

## Slide 8 - Across languages · Vusat · 0:55

*Left panel: tested on Azerbaijani. Right panel: tested on English.*

Thanks, Habib. On the left the models are tested on Azerbaijani; on the right, on English. Direct transfer fails in both directions. Trained on English, the models call 78 percent of the Azerbaijani clips "sad".

But if we standardise each corpus separately, which needs no labels, English to Azerbaijani rises to 0.32, the same as training on Azerbaijani itself. Azerbaijani to English rises from at most 0.26 to 0.44. So much of the gap comes from differences between the two corpora, such as recording, mixing and acting style, and not only from language. Training on both languages gives our best Azerbaijani result, 0.344, but it lowers English for the linear models.

## Slide 9 - Robustness and cost · Vusat · 0:35

*Point to the white-noise panel, then the three numbers.*

With white noise at 20 decibels, the SVM falls to 0.11, while the CNN keeps 0.5. Film background noise does less damage. All models are cheap: the CNN needs about four milliseconds per clip, logistic regression is nine kilobytes, and even the slowest model runs more than 30 times faster than real time.

## Slide 10 - Demo · Vusat · 1:30

*Switch the screen share to the browser with the app.*

Let's see the system working. We started it with one command, `streamlit run app/streamlit_app.py`.

*Sidebar: main model `bilingual4_svm`. Main area: Use an example, then azerbaijani mehelle 2003 excerpt 16m30s. Scroll to the results.*

First, Azerbaijani. This is one minute from the film *Məhəllə*, which we never used for training. The app finds the speech segments, predicts emotion probabilities for each one, and gives an overall prediction. Here is the emotion timeline: each colour is an emotion, and the strip at the bottom shows the top label for each segment.

*Scroll to the segment table and play one segment.*

We can play any segment to listen to it. This excerpt has no labels, so we can't say whether the predictions are right, and after our results we would treat them only as a rough indication.

*Sidebar: switch the main model to `english4_svm`. Choose the example english ravdess actor03 angry.*

Now English, with the English model. It predicts angry. To be fair, this actor was in the training data, so this shows that the pipeline works, not how accurate it is.

*Switch the screen share back to the slides.*

## Slide 11 - What we learned · Vusat · 0:45

*Conclusion slide.*

To sum up. On English acted speech, simple features and models reach about 0.64 macro-F1 and cost a few milliseconds per clip. On unseen Azerbaijani films, every model is close to chance, and transfer between the languages only works after normalising each corpus. Our main limitations are acted speech, one annotator per Azerbaijani clip and no speaker IDs. The next step is a second annotation to measure label quality. The box at the bottom is our AI use disclosure, the same text as in the README: we used Claude as a coding and writing assistant, while the research question, the datasets, the annotation and the data permission were handled by the team, and we ran the experiments and checked every reported number ourselves.

## Slide 12 - Thank you · Vusat · 0:05

*Thank-you slide.*

Thank you very much for your attention.

---

## Part B: after recording

1. **Check the length.** The video must be under 10:00. If it is longer, trim the start and end in QuickTime Player (Edit → Trim), or re-record the slide that ran long.
2. **Upload it** using one of these:
   - **YouTube:** Create → Upload video → visibility **Unlisted**.
   - **Google Drive:** Share → General access → **Anyone with the link**, Viewer.
3. **Add the link to the README.** Replace both placeholders: "**link will be added here after upload**" at the top and "_to be added after upload_" under "Recorded presentation". Then run:

   ```bash
   git add README.md
   git commit -m "Add recorded presentation link"
   git push
   ```

4. **Test the link.** Open it in a private browser window while logged out, and check that it plays.

If the browser shows a blank page during the demo, reload http://localhost:8501. If port 8501 is busy, run `streamlit run app/streamlit_app.py --server.port 8502`.

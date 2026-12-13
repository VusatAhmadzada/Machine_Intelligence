# ADA clip selection

`ada_selection.csv` (**private, not in the public repository**) lists the 500
segments chosen from the ADA University annotations (Mammadli, Huseynova,
Majid & Rustamov, 2023). It marks 100 per emotion (neutral, angry, happy, sad)
as `primary` and 25 per emotion as `reserve`. It holds IDs, timestamps and the
original labels, but no audio. Because the permission covers reuse rather
than publication, the file is git-ignored and shared within the team; put it
in this folder.

How the segments were chosen (seed 2026):

1. Start from all 7,377 Label Studio segments (`all_data.csv`; the same
   labels as `chunks_with_labels.csv`, checked row by row).
2. Drop recordings that would leak or cannot be credited: the *Qaynana*
   recording (the same film as the project's own annotations), the `0924*`
   recordings (unknown source), the annotators' own acted recordings
   (personal data) and `yuxu part5` (an exact copy of another task).
3. Keep segments with one of the four project labels, 1–8 s long, that do
   not overlap another labelled segment.
4. Keep only segments whose pre-cut file `ALL_VOICES/newSong<row>_<segment>.wav`
   exists in the copy the team received (3,689 of 7,377 files).
5. Per emotion, spread the 100 primary clips as evenly as possible over the
   13 films, then spread each film's clips evenly through its recordings.

`src/extract_ada_clips.py` (standard-library Python) copies the primary clips
out of a local `ALL_VOICES` folder into one ZIP with a checksum manifest.
`src/import_ada_clips.py` then validates them and writes
`../imported/ada_film_clips.csv` (also private).

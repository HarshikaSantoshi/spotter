# Data cleaning

Source slice: 148 videos (squat, push_up, bicep_curl; side view; 480p). Duplicates were found by MD5 hash of the video files.
The `split` column from `labels.csv` was not changed; clips were only removed.

## Removed clips (18)

| file | split | reason |
|---|---|---|
| bicep_curl/bad/subject_021_bicep_curl_bad_side.mp4 | train | Identical video file labelled both good and bad for subject 021 (bicep_curl); label conflict, both copies removed |
| bicep_curl/bad/subject_023_bicep_curl_bad_side.mp4 | train | Identical video file labelled both good and bad for subject 023 (bicep_curl); label conflict, both copies removed |
| bicep_curl/bad/subject_024_bicep_curl_bad_side.mp4 | train | Identical video file labelled both good and bad for subject 024 (bicep_curl); label conflict, both copies removed |
| bicep_curl/bad/subject_026_bicep_curl_bad_side.mp4 | train | Exact duplicate of bicep_curl/bad/subject_015 (same label, both train); kept subject_015 |
| bicep_curl/good/subject_021_bicep_curl_good_side.mp4 | train | Identical video file labelled both good and bad for subject 021 (bicep_curl); label conflict, both copies removed |
| bicep_curl/good/subject_023_bicep_curl_good_side.mp4 | train | Identical video file labelled both good and bad for subject 023 (bicep_curl); label conflict, both copies removed |
| bicep_curl/good/subject_024_bicep_curl_good_side.mp4 | train | Identical video file labelled both good and bad for subject 024 (bicep_curl); label conflict, both copies removed |
| bicep_curl/good/subject_026_bicep_curl_good_side.mp4 | train | Exact duplicate of bicep_curl/good/subject_015 (same label, both train); kept subject_015 |
| push_up/bad/subject_014_push_up_bad_side.mp4 | train | Identical to push_up/bad/subject_020 (train vs val leak); train copy removed, val copy kept |
| push_up/bad/subject_019_push_up_bad_side.mp4 | val | Identical video file labelled both good and bad for subject 019 (push_up); label conflict, both copies removed |
| push_up/good/subject_013_push_up_good_side.mp4 | val | Exact duplicate of push_up/good/subject_010 (same label, both val); kept subject_010 |
| push_up/good/subject_019_push_up_good_side.mp4 | val | Identical video file labelled both good and bad for subject 019 (push_up); label conflict, both copies removed |
| squat/bad/subject_006_squat_bad_side.mp4 | train | Exact duplicate of squat/bad/subject_005 (same label, both train); kept subject_005 |
| squat/bad/subject_023_squat_bad_side.mp4 | train | Identical video file labelled both good and bad for subject 023 (squat); label conflict, both copies removed |
| squat/bad/subject_026_squat_bad_side.mp4 | train | Identical to squat/good/subject_015 (good vs bad label conflict); both removed |
| squat/good/subject_006_squat_good_side.mp4 | train | Exact duplicate of squat/good/subject_005 (same label, both train); kept subject_005 |
| squat/good/subject_015_squat_good_side.mp4 | train | Identical to squat/bad/subject_026 (good vs bad label conflict); both removed |
| squat/good/subject_023_squat_good_side.mp4 | train | Identical video file labelled both good and bad for subject 023 (squat); label conflict, both copies removed |

## Counts before cleaning
Train 118, val 30, total 148.

| split | exercise | good | bad | total |
|---|---|---|---|---|
| train | squat | 20 | 20 | 40 |
| train | push_up | 19 | 19 | 38 |
| train | bicep_curl | 20 | 20 | 40 |
| val | squat | 5 | 5 | 10 |
| val | push_up | 5 | 5 | 10 |
| val | bicep_curl | 5 | 5 | 10 |

## Counts after cleaning (final)
Train 103, val 27, total 130.

| split | exercise | good | bad | total |
|---|---|---|---|---|
| train | squat | 17 | 17 | 34 |
| train | push_up | 19 | 18 | 37 |
| train | bicep_curl | 16 | 16 | 32 |
| val | squat | 5 | 5 | 10 |
| val | push_up | 3 | 4 | 7 |
| val | bicep_curl | 5 | 5 | 10 |

## Notes
- Kept same-label duplicates within a split once (first subject number kept).
- Subject 003's bicep_curl good file is named `subject_003_bicep_good_side.mp4` in the source dataset; it was kept as is.
- Val is small (27 videos), so each video is worth about 3.7 accuracy points.

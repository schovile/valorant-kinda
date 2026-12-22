#!/bin/bash
# all versions of the finished film: ./deliver.sh   (needs film/m*.mkv = the edited parts in order, and snd/all.wav)
# film/film.mkv      picture and sound joined, high quality, source of everything below
# page/site/*.mp4    three sizes for the web page: 480p and 720p H.264, 1080p AV1 with synthesized grain
# film/film_1080.mp4 the file to keep
set -e; cd "$(dirname "$0")"; . venv/bin/activate; V="ffmpeg -v error -y"; mkdir -p page/site film/log; rm -f page/site/film-*.mp4
for f in $(ls film/m[0-9]*.mkv | sort -V); do echo "file '$PWD/$f'"; done > film/parts.txt
$V -f concat -safe 0 -i film/parts.txt -i snd/all.wav -map 0:v -map 1:a -c:v copy -c:a pcm_s16le -shortest film/film.mkv
n=$(ffprobe -v error -count_packets -select_streams v -show_entries stream=nb_read_packets -of csv=p=0 film/film.mkv | tr -d ,); want=$(python -c "from edl import timeline as t,CREDITS as c;print(t()[1]+c)"); echo "frames $n of $want"; [ "$n" = "$want" ]
T=$(python -c "print($n/24)"); kbps(){ python -c "print(int($1*8000/$T-$2))"; }                                     # kbps MEGABYTES AUDIO_KBPS -> video bit rate
two(){ # two FILTER MEGABYTES AUDIO PROFILE OUT : H.264 in two passes, to a fixed size
  local b=$(kbps $2 $3) l=film/log/$(basename $5 .mp4); local o="-vf $1,format=yuv420p -c:v libx264 -preset slow -profile:v $4 -b:v ${b}k -maxrate $((b*5/2))k -bufsize $((b*5))k -g 96 -passlogfile $l"
  $V -i film/film.mkv $o -pass 1 -an -f null - && $V -i film/film.mkv $o -pass 2 -c:a aac -b:a ${3}k -movflags +faststart $5 && echo "done $5 $(stat -c %s $5)"; }
# small versions first: they are what a slow connection gets, and they are quick
two "scale=854:480:flags=lanczos,hqdn3d=1.5:1.2:4:4" 8.3 64 main page/site/film-480.mp4 &
two "scale=1280:720:flags=lanczos,hqdn3d=1.2:1:3:3" 19 112 high page/site/film-720.mp4 &
wait; for f in 480 720; do [ -s page/site/film-$f.mp4 ]; done; echo SMALL DONE
$V -i film/film.mkv -vf format=yuv420p10le -c:v libsvtav1 -preset 6 -b:v $(kbps 29 128)k -g 120 -svtav1-params "rc=1:film-grain=8:film-grain-denoise=1" -c:a aac -b:a 128k -movflags +faststart page/site/film-1080.mp4 2>film/log/av1.txt; echo "done page/site/film-1080.mp4 $(stat -c %s page/site/film-1080.mp4)"; echo PAGE DONE
two "hqdn3d=.6:.5:1.5:1.5" ${KEEP_MB:-95} 192 high film/film_1080.mp4
echo ALL DONE

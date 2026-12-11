set -eu
[ -s real14/head1 ]
for i in 1 2;do
(
 ffmpeg -y -v error -threads 3 -ss 1053 -i real14/head$i -t 330 -vn -ac 1 -ar 12000 real14/audio$i.wav
) &
done
wait
ffmpeg -y -v error -threads 4 -ss 1053 -i real14/head1 -t 330 -an -filter_threads 1 -vf 'fps=4,scale=750:-2' -q:v 3 real14/proxy_%05d.jpg

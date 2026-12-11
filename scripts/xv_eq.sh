for n in A_clone B_maledeep C_maleauth; do
  ffmpeg -y -loglevel error -i xv_$n.wav \
    -af highpass=f=70,equalizer=f=3000:t=q:w=1:g=3,equalizer=f=6000:t=q:w=1.5:g=4,equalizer=f=9000:t=q:w=2:g=5,loudnorm=I=-16:TP=-1.5 \
    -codec:a libmp3lame -b:a 192k XVibe_${n}_EQ.mp3
done

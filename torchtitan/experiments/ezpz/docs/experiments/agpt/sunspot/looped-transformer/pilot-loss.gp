set terminal pngcairo size 1200,460 font 'Helvetica,12'
set output 'figures/pilot-loss.png'
set datafile separator ','
set multiplot layout 1,3
set xlabel 'Optimizer step'
set ylabel 'Training cross-entropy'
set key top right
do for [size in '2b 4b 10b'] {
set title sprintf('AGPT %s',size)
plot for [arm in 'dense looped'] 'pilot-steps.csv' using (strcol(2) eq sprintf('agpt-%s%s',size,arm eq 'dense' ? '' : '-looped') ? column(3) : 1/0):5 with lines lw 2 title arm
}
unset multiplot

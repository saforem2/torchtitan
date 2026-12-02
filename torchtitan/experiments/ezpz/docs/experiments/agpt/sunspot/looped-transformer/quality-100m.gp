set terminal pngcairo size 950,440 font 'Helvetica,12'
set output 'figures/quality-100m.png'
set multiplot layout 1,2
set xlabel 'Training tokens (millions)'
set xtics (50,100)
set xrange [46:104]
set key top right
do for [j=2:4:2] {
set ylabel (j==2?'Validation cross-entropy':'Validation perplexity')
plot for [k=0:1] 'quality-100m.tsv' every ::2 using ($1/1e6):(column(j+k)) with linespoints lw 2 pt (k+5) title (k==0?'Dense':'Looped')
}
unset multiplot

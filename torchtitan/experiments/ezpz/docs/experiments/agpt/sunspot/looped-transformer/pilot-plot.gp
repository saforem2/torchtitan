set terminal pngcairo size 1150,480 font 'Helvetica,13'
set output 'figures/pilot-measured.png'
set multiplot layout 1,2
set style data histograms
set style fill solid 0.9 border -1
set boxwidth 0.85
set yrange [0:*]
set ylabel 'Thousands of tokens / second'
set title 'Aggregate training throughput'
plot 'pilot-performance.tsv' using 2:xtic(1) title 'Dense' lc rgb '#39589b', '' using 3 title 'Looped' lc rgb '#008673'
set ylabel 'GiB per tile'
set title 'Peak reported device memory'
plot 'pilot-performance.tsv' using 4:xtic(1) title 'Dense' lc rgb '#39589b', '' using 5 title 'Looped' lc rgb '#008673'
unset multiplot

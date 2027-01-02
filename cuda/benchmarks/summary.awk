# Prints the median of each version's runs, and the speedup over the first version
function median(v, col,    n, i, j, t, a){
    n = runs[v]
    for (i = 1; i <= n; i++) a[i] = data[v, i, col]
    for (i = 2; i <= n; i++) for (j = i; j > 1 && a[j-1] > a[j]; j--){ t = a[j]; a[j] = a[j-1]; a[j-1] = t }
    return n % 2 ? a[(n+1)/2] : (a[n/2] + a[n/2+1]) / 2
}
NR > 1 {
    if (!($1 in runs)) order[++count] = $1
    runs[$1]++
    for (i = 2; i <= NF; i++) data[$1, runs[$1], i] = $i + 0
}
END {
    printf "%-17s %5s %11s %9s %11s %9s %12s %12s\n", "MEDIANS", "runs", "program s", "speedup", "loop s", "speedup", "calc ms", "momentum ms"
    for (k = 1; k <= count; k++){
        v = order[k]; total = median(v, 7); loop = median(v, 6)
        if (k == 1){ firstTotal = total; firstLoop = loop }
        printf "%-17s %5d %11.2f %8.2fx %11.2f %8.2fx %12.3f %12.3f\n", v, runs[v], total, firstTotal / total, loop, firstLoop / loop, median(v, 8), median(v, 9)
    }
}

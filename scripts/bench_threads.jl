"""
Benchmark Korg.synthesize with current thread count across wavelength ranges.
Run twice to compare:
    JULIA_NUM_THREADS=1    julia bench_threads.jl
    JULIA_NUM_THREADS=auto julia bench_threads.jl
"""

using Korg

nthreads = Threads.nthreads()
println("Julia threads: $nthreads")

linelist = Korg.get_VALD_solar_linelist()

A_X = Korg.format_A_X(0.0)
atm = Korg.interpolate_marcs(5777.0, 4.44, A_X)

ranges = [
    (5160.0, 5210.0, "50 Å"),
    (5000.0, 5500.0, "500 Å"),
    (4000.0, 7000.0, "3000 Å"),
]

# Warm-up
println("Warm-up run...")
Korg.synthesize(atm, linelist, A_X, (5160.0, 5210.0); vmic=1.0)

N = 3
for (wmin, wmax, label) in ranges
    println("\n--- $label window ($wmin – $wmax Å) ---")
    times = Float64[]
    for i in 1:N
        t = @elapsed Korg.synthesize(atm, linelist, A_X, (wmin, wmax); vmic=1.0)
        push!(times, t)
        println("  run $i: $(round(t; digits=3)) s")
    end
    median_t = sort(times)[N ÷ 2 + 1]
    println("  Threads: $nthreads  |  Median: $(round(median_t; digits=3)) s")
end

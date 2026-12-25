import re

def quick_check(filename):
    with open(filename, 'r') as f:
        log = f.read()

    converged_sections = log.split("THE OPTIMIZATION HAS CONVERGED")

    # Lists to store data for the file output
    results = []

    if len(converged_sections) <= 1:
        print("No completed points found yet.")
        return

    print(f"{'Point':>6} | {'S0 (SCF)':>14} | {'S1 (tot)':>14} | {'Gap (eV)':>8}")
    print("-" * 55)

    for i, section in enumerate(converged_sections[:-1]):
        s0_m = re.findall(r"E\(SCF\)\s+=\s+(-?\d+\.\d+)", section)
        s1_m = re.findall(r"E\(tot\)\s+=\s+(-?\d+\.\d+)", section)
        if s0_m and s1_m:
            s0, s1 = float(s0_m[-1]), float(s1_m[-1])
            gap = (s1 - s0) * 27.2114
            print(f"{i:6d} | {s0:14.8f} | {s1:14.8f} | {gap:8.3f}")
            results.append((i, s0, s1))

    # Write the xmgrace-compatible file
    with open("energies.dat", "w") as f:
        # xmgrace header information
        f.write("@ title \"Vitamin D Model Scan: S0 vs S1\"\n")
        f.write("@ xaxis label \"Scan Step\"\n")
        f.write("@ yaxis label \"Energy [Eh]\"\n")
        f.write("@ s0 legend \"S0 (Ground State)\"\n")
        f.write("@ s1 legend \"S1 (Excited State)\"\n")
        f.write("@ type xy\n")

        # Write data points
        for res in results:
            f.write(f"{res[0]} {res[1]} {res[2]}\n")

    print(f"\nFile 'energies.dat' has been updated with {len(results)} points.")

    # print with XMGrace: xmgrace -nxy energies.dat

quick_check("1.scan.out")

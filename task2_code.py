"""Task 2 entry point. Runs the common reproducible model and writes Figure 2."""
import assignment1
print(f"Task 2: v_PI(x0)={assignment1.VPI[assignment1.S0]:.10f}; "
      f"greedy action={assignment1.ACTION_NAMES[assignment1.PIPI[assignment1.S0]]}")

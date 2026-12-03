"""Task 1 entry point. Runs the common reproducible model and writes Figure 1."""
import assignment1
print(f"Task 1: v*(x0)={assignment1.VSTAR[assignment1.S0]:.10f}; "
      f"greedy action={assignment1.ACTION_NAMES[assignment1.PISTAR[assignment1.S0]]}")

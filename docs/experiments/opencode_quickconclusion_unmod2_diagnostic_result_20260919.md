# Early-rescue step-2 diagnostic result

The step-2 treatment tied the promoted step-6 source at 4/43 exact top-2 outputs under the fixed 1200-second clock, but it was worse on the remaining evidence: two returned tasks versus three, 2.0 versus 2.1667 official points, 6.28M versus 3.44M total tokens, nine versus fifteen modified solvers, and median first verifier at 598 versus 262 seconds.

The treatment's apparently better startup-through-cleanup rate, 11.96 versus 10.99 outputs/hour, is not a valid advantage: the source clock includes a 110-second stuck-sandbox cleanup defect that has since been fixed. Fixed-clock output rate is tied at 12/hour.

Reject `max_unmodified_solver_steps=2`. Keep step 6 and do not dispatch the conditionally prepared fresh step-2 pair. The trace mechanism is consistent with premature rescue synchronizing expensive sessions and delaying executable verification.

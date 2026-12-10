(define (problem three-needle-problem)

(:domain needle-threading)

; objects present in environment
(:objects psm1 psm2 - arm needle1 needle2 needle3 - needle)

(:init 
; thread ownership
(holding psm1)(empty psm2)
; psm availability
(available psm1)(available psm2)
; Arm distinction
(different-arm psm1 psm2)
(different-arm psm2 psm1)
; Needle state
(unthreaded needle1)
(unthreaded needle2)
(unthreaded needle3)
; Needle ordering
(can-thread needle1)
(active-threading needle1)
(next-needle needle1 needle2)
(next-needle needle2 needle3)
; PSM1 entry reachability
(reachable-entry psm1 needle1)
(reachable-entry psm1 needle2)
(reachable-entry psm1 needle3)
; PSM2 entry reachability
(reachable-entry psm2 needle1)
(reachable-entry psm2 needle2)
(reachable-entry psm2 needle3)
; PSM1 exit reachability
(reachable-exit psm1 needle1)
(reachable-exit psm1 needle2)
(reachable-exit psm1 needle3)
; PSM2 exit reachability
(reachable-exit psm2 needle1)
(reachable-exit psm2 needle2)
(reachable-exit psm2 needle3)
)

; desired goal state
(:goal(and
    (threaded needle1)
    (threaded needle2)
    (threaded needle3)
))
)
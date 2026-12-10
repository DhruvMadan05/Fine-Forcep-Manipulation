(define (domain needle-threading)

(:requirements :strips :typing)

; similar to classes in python
(:types
    arm
    needle
)

; boolean facts about the environment
; ?a represents a variable that can be assigned any object of its type
(:predicates

    ; Thread ownership
    (holding ?a - arm)
    (empty ?a - arm)

    ; Arm positions
    (at-entry ?a - arm ?n - needle)
    (at-exit ?a - arm ?n - needle)

    ; Arm reachability
    (reachable-entry ?a - arm ?n - needle)
    (reachable-exit ?a - arm ?n - needle)

    ; Needle state
    (unthreaded ?n - needle)
    (inserted ?n - needle)
    (threaded ?n - needle)
    (active-threading ?n - needle)

    ; Thread handoff state
    (pushed-by ?a - arm ?n - needle)
    (received-by ?a - arm ?n - needle)

    ; Needle ordering
    (can-thread ?n - needle)
    (next-needle ?n1 - needle ?n2 - needle)

    ; Arm distinction
    (different-arm ?a1 - arm ?a2 - arm)

    ; Arm movement state
    (available ?a - arm)
    (at-insertion ?a - arm ?n - needle)
    (at-pull-through ?a - arm ?n - needle)
)

; pushes the thread through the needle eye
(:action push
    :parameters (?a1 - arm ?a2 - arm ?n - needle)
    :precondition (and (different-arm ?a1 ?a2)(holding ?a1)(empty ?a2)(at-entry ?a1 ?n)(at-exit ?a2 ?n)(reachable-entry ?a1 ?n)
        (unthreaded ?n)(can-thread ?n))
    :effect (and (inserted ?n)(pushed-by ?a1 ?n)(not (unthreaded ?n))(not (at-entry ?a1 ?n))
        (at-insertion ?a1 ?n))
)
; moves the specified arm to the entry point
(:action move-entry
    :parameters(?a - arm ?n - needle)
    :precondition(and (holding ?a)(available ?a)(reachable-entry ?a ?n)(unthreaded ?n)(can-thread ?n))
    :effect(and (at-entry ?a ?n)(not (available ?a)))
)
; moves specified arm to the exit point
(:action move-exit
    :parameters(?a - arm ?n - needle)
    :precondition(and (empty ?a)(available ?a)(reachable-exit ?a ?n)(can-thread ?n)(active-threading ?n))
    :effect(and (at-exit ?a ?n)(not (available ?a)))
)
; grasps the thread from the exit point after inserting
(:action grasp

    :parameters (?a1 - arm ?a2 - arm ?n - needle)
    :precondition(and (different-arm ?a1 ?a2)(holding ?a1)(empty ?a2)(inserted ?n)(at-insertion ?a1 ?n)(pushed-by ?a1 ?n)(at-exit ?a2 ?n)(reachable-exit ?a2 ?n)(can-thread ?n))
    :effect(and (received-by ?a2 ?n)(holding ?a2)(not (empty ?a2)))
)
; pushing arm releases the thread
(:action release
    :parameters(?a1 - arm ?a2 - arm ?n - needle)
    :precondition(and (different-arm ?a1 ?a2)(holding ?a1)(holding ?a2)(inserted ?n)(can-thread ?n)(pushed-by ?a1 ?n)(received-by ?a2 ?n)(at-insertion ?a1 ?n)(at-exit ?a2 ?n))
    :effect(and (not (holding ?a1))(empty ?a1))
)
; threads thread through needle eye
(:action thread-needle-through
    :parameters(?a1 - arm ?a2 - arm ?n - needle)
    :precondition(and (different-arm ?a1 ?a2)(pushed-by ?a1 ?n)(holding ?a2)(inserted ?n)(empty ?a1)(can-thread ?n)(received-by ?a2 ?n)(at-insertion ?a1 ?n)(at-exit ?a2 ?n))
    :effect(and (threaded ?n)(not (inserted ?n))(not (pushed-by ?a1 ?n))(not (received-by ?a2 ?n))(not (at-exit ?a2 ?n))(at-pull-through ?a2 ?n)(not (active-threading ?n)))
)
; moves pushing arm away from needle
(:action move-back-pushing
    :parameters(?a - arm ?n - needle)
    :precondition(and (empty ?a)(threaded ?n)(at-insertion ?a ?n))
    :effect(and (available ?a)(not (at-insertion ?a ?n)))
    )
; moves receiving arm away from needle
(:action move-back-receiving
    :parameters(?a - arm ?n - needle)
    :precondition(and (holding ?a)(threaded ?n)(at-pull-through ?a ?n))
    :effect(and (available ?a)(not (at-pull-through ?a ?n)))
)
;advances process to next needle
(:action advance-needle
    :parameters(?a1 - arm ?a2 - arm ?n1 - needle ?n2 - needle)
    :precondition(and (different-arm ?a1 ?a2)(available ?a1)(available ?a2)(threaded ?n1)(can-thread ?n1)(next-needle ?n1 ?n2)(unthreaded ?n2))
    :effect(and (not (can-thread ?n1))(can-thread ?n2)(active-threading ?n2))
)
)
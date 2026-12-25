// src/simulate.rs. Up to `at` the nodes before it move the piece; later nobody asks this shader:
// the places are read from the store of the simulation.
SimulateOut simulate(SimulateIn my)
{
    return { my.place, my.turn };
}

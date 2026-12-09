#ifndef DATAIO_KGSGF_H_
#define DATAIO_KGSGF_H_

#include "../dataio/sgf.h"

//The fork's SGF handling for writetrainingdata, kept out of command/writetrainingdata.cpp so that file stays closer
//to upstream's.
namespace KgSgf {
  //Some SGFs record free handicap placement as black moves before play begins. Make those moves root placements,
  //so that replay starts where play does. handicap is the game's HA, or negative when the SGF gives none; maxHandicap
  //bounds the stones inferred without HA. Throws StringError when the opening's black stones do not match HA.
  void normalizeHandicapOpening(CompactSgf& sgf, int handicap, int maxHandicap);
}

#endif // DATAIO_KGSGF_H_

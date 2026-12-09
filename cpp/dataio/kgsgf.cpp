#include "../dataio/kgsgf.h"

#include <algorithm>

void KgSgf::normalizeHandicapOpening(CompactSgf& sgf, int handicap, int maxHandicap) {
  if(handicap == 0 || handicap == 1)
    return;
  size_t setupStones = 0;
  for(const Move& placement: sgf.placements) {
    if(placement.pla == P_WHITE)
      return;
    if(placement.pla == P_BLACK)
      setupStones++;
  }
  // If HA is already satisfied in the root, the first black move is part of play.
  if(handicap >= 0 && setupStones == (size_t)handicap)
    return;

  auto isBlackStone = [](const Move& move) { return move.pla == P_BLACK && move.loc != Board::PASS_LOC; };
  size_t stones = setupStones;
  auto firstPlay = sgf.moves.begin();
  for(; firstPlay != sgf.moves.end(); ++firstPlay) {
    if(isBlackStone(*firstPlay)) {
      stones++;
      continue;
    }
    // Only an explicit, unfinished handicap makes a white pass between stones unambiguous.
    if(firstPlay->pla == P_WHITE && firstPlay->loc == Board::PASS_LOC && handicap > 1 &&
       stones > 0 && stones < (size_t)handicap && firstPlay+1 != sgf.moves.end() && isBlackStone(*(firstPlay+1)))
      continue;
    break;
  }
  if(handicap >= 0 && stones != (size_t)handicap)
    throw StringError("Opening black stone count does not match HA");
  if(firstPlay == sgf.moves.end())
    return;
  // Without HA, infer placement only from multiple black plays followed by White.
  if(handicap < 0 && (firstPlay->pla != P_WHITE || stones - setupStones < 2 || stones > (size_t)maxHandicap))
    return;

  for(auto it = sgf.moves.begin(); it != firstPlay; ++it) {
    if(it->pla == P_WHITE)
      continue;
    // A root AE at this point precedes the opening move. Keep other setup entries
    // intact so the regular board setup still checks for duplicate placements.
    auto empty = std::find_if(sgf.placements.begin(),sgf.placements.end(),[&](const Move& placement) {
      return placement.pla == C_EMPTY && placement.loc == it->loc;
    });
    if(empty != sgf.placements.end())
      *empty = *it;
    else
      sgf.placements.push_back(*it);
  }
  sgf.moves.erase(sgf.moves.begin(),firstPlay);
}

#include "../tests/tests.h"

#include <algorithm>
#include <iterator>
#include <iomanip>

#include "../core/fileutils.h"
#include "../dataio/sgf.h"
#include "../neuralnet/nninputs.h"
#include "../search/asyncbot.h"
#include "../search/evalcache.h"
#include "../search/searchnode.h"
#include "../search/searchnodetable.h"
#include "../program/playutils.h"
#include "../program/setup.h"
#include "../tests/testsearchcommon.h"

using namespace std;
using namespace TestCommon;
using namespace TestSearchCommon;

//Exercise selection through public search APIs with controlled retained statistics. These
//fixtures cover masks in the visit-cap and territory-pass paths independently of a real net.
static void runRootReuseInvariantTests(const string& modelFile) {
  Logger logger(nullptr,false,false,false);
  NNEvaluator* nnEval = startNNEval(modelFile,logger,"root-reuse-invariants",9,9,0,true,false,false,true,false);
  Board board(9,9);
  for(Player pla: {P_BLACK,P_WHITE}) {
    for(int numThreads: {1,4}) {
      SearchParams params;
      params.maxVisits = 80;
      params.numThreads = numThreads;
      params.cpuctExploration *= 4;
      params.rootSymmetryPruning = true;
      Search search(params,nnEval,&logger,"root-reuse-fresh-symmetry");
      BoardHistory hist(board,pla,Rules::getTrompTaylorish(),0,BoardHistoryModes(false,false));
      search.setPosition(pla,board,hist);
      auto setMask = [&](const vector<int>& active, const vector<int>& inactive) {
        search.setAvoidMoveUntilByLoc(pla == P_BLACK ? active : inactive,
                                     pla == P_WHITE ? active : inactive,true);
      };
      vector<int> mask(Board::MAX_ARR_SIZE,0);
      mask[Board::PASS_LOC] = 1;
      setMask(mask,{});
      search.runWholeSearch(pla);
      // No prior tree needed preserving, and avoiding pass does not break board symmetry.
      testAssert(!search.rootRestrictionReuseActive);
      testAssert(search.rootSymmetryPruningEnabled());
      testAssert(search.rootSymmetries.size() == 8);
      int representatives = 0;
      for(int y = 0; y<9; y++)
        for(int x = 0; x<9; x++)
          representatives += !search.rootSymDupLoc[Location::getLoc(x,y,board.x_size)];
      testAssert(representatives == 15);
      SearchNode* retainedRoot = search.rootNode;
      int64_t retainedVisits = search.getRootVisits();
      auto children = retainedRoot->getChildren();
      struct RetainedChild {
        SearchNode* node;
        Loc move;
        int64_t edgeVisits;
        int64_t visits;
      };
      vector<RetainedChild> retainedChildren;
      Loc retainedMove = Board::NULL_LOC;
      Loc duplicateMove = Board::NULL_LOC;
      for(int i = 0; i<children.getCapacity() && children[i].getIfAllocated() != NULL; i++) {
        SearchNode* child = children[i].getIfAllocated();
        Loc move = children[i].getMoveLoc();
        retainedChildren.push_back({child,move,children[i].getEdgeVisits(),child->stats.visits.load()});
        // Pick an explored representative with a nontrivial orbit. Pass and the center
        // are singleton orbits, so excluding either would not exercise a representative change.
        if(retainedMove == Board::NULL_LOC && move != Board::PASS_LOC) {
          for(int y = 0; y<9; y++) {
            for(int x = 0; x<9; x++) {
              Loc loc = Location::getLoc(x,y,board.x_size);
              if(search.rootSymDupLoc[loc] && search.rootSymRepresentativeLoc[loc] == move) {
                retainedMove = move;
                duplicateMove = loc;
              }
            }
          }
        }
      }
      testAssert(retainedMove != Board::NULL_LOC && duplicateMove != Board::NULL_LOC);
      vector<bool> retainedDupLoc(search.rootSymDupLoc,search.rootSymDupLoc + Board::MAX_ARR_SIZE);
      vector<int> retainedSymmetries = search.rootSymmetries;
      auto checkRetained = [&](bool pruningEnabled) {
        testAssert(search.rootNode == retainedRoot);
        testAssert(search.getRootVisits() == retainedVisits);
        testAssert(search.rootRestrictionReuseActive);
        testAssert(search.rootSymmetryPruningEnabled() == pruningEnabled);
        auto currentChildren = search.rootNode->getChildren();
        testAssert(currentChildren.getCapacity() == children.getCapacity());
        for(int i = 0; i<(int)retainedChildren.size(); i++) {
          const RetainedChild& retained = retainedChildren[i];
          testAssert(currentChildren[i].getIfAllocated() == retained.node);
          testAssert(currentChildren[i].getMoveLoc() == retained.move);
          testAssert(currentChildren[i].getEdgeVisits() == retained.edgeVisits);
          testAssert(retained.node->stats.visits.load() == retained.visits);
        }
        if((int)retainedChildren.size() < currentChildren.getCapacity())
          testAssert(currentChildren[retainedChildren.size()].getIfAllocated() == NULL);
        if(pruningEnabled) {
          testAssert(search.rootSymmetries == retainedSymmetries);
          for(int loc = 0; loc<Board::MAX_ARR_SIZE; loc++)
            testAssert(search.rootSymDupLoc[loc] == retainedDupLoc[loc]);
        }
        else {
          testAssert(search.rootSymmetries == vector<int>({0}));
          for(int loc = 0; loc<Board::MAX_ARR_SIZE; loc++)
            testAssert(!search.rootSymDupLoc[loc]);
        }
      };
      auto transition = [&](const vector<int>& active, const vector<int>& inactive, bool pruningEnabled) {
        setMask(active,inactive);
        search.beginSearch(false);
        checkRetained(pruningEnabled);
      };
      // Equivalent support, pass-only changes, inactive-color restrictions, and excluding
      // an existing duplicate leave the root's representatives and symmetries unchanged.
      transition({}, {}, true);
      vector<int> allZero(Board::MAX_ARR_SIZE,0);
      transition(allZero,allZero,true);
      transition({}, {}, true);
      transition(mask,{},true);
      mask[Board::PASS_LOC] = 0;
      mask[retainedMove] = 1;
      transition({},mask,true);
      mask[retainedMove] = 0;
      mask[duplicateMove] = 1;
      transition(mask,{},true);
      testAssert(search.isReuseExcludedRootMove(duplicateMove));
      testAssert(!search.isReuseExcludedRootMove(retainedMove));
      // Excluding the representative changes the duplicate map. Keep its child hidden
      // without pruning it, and never reactivate symmetry pruning on this retained tree.
      mask[duplicateMove] = 0;
      mask[retainedMove] = 1;
      transition(mask,{},false);
      testAssert(search.isReuseExcludedRootMove(retainedMove));
      transition({}, {}, false);
      testAssert(!search.isReuseExcludedRootMove(retainedMove));
      transition(allZero,allZero,false);
      search.clearSearch();
      testAssert(!search.rootRestrictionReuseActive);
      setMask(mask,{});
      search.runWholeSearch(pla);
      testAssert(!search.rootRestrictionReuseActive);
      testAssert(search.rootSymmetryPruningEnabled());
      testAssert(search.rootSymmetries.size() == 8);
      // The fresh tree used another representative. Removing that mask disables pruning
      // again, then playing an explored move must reset the sticky state even on promotion.
      setMask({},{});
      search.beginSearch(false);
      testAssert(!search.rootSymmetryPruningEnabled());
      auto freshChildren = search.rootNode->getChildren();
      Loc playedMove = Board::NULL_LOC;
      int64_t bestEdgeVisits = 0;
      for(int i = 0; i<freshChildren.getCapacity() && freshChildren[i].getIfAllocated() != NULL; i++) {
        if(freshChildren[i].getMoveLoc() != Board::PASS_LOC &&
           freshChildren[i].getIfAllocated()->getNNOutput() != NULL && freshChildren[i].getEdgeVisits() > bestEdgeVisits) {
          playedMove = freshChildren[i].getMoveLoc();
          bestEdgeVisits = freshChildren[i].getEdgeVisits();
        }
      }
      testAssert(playedMove != Board::NULL_LOC);
      testAssert(search.makeMove(playedMove,pla));
      testAssert(search.rootNode != NULL);
      testAssert(!search.rootRestrictionReuseActive);
      testAssert(search.rootVisitCapStartVisits == 0);
      search.beginSearch(false);
      testAssert(search.rootSymmetryPruningEnabled());
    }
  }
  // Equivalent first-ply masks must preserve a frozen root even before any reuse
  // transition has occurred. Exercise tree search and graph search with its eval cache.
  for(Player pla: {P_BLACK,P_WHITE}) {
    for(bool useGraphSearch: {false,true}) {
      for(int numThreads: {1,4}) {
        SearchParams params;
        params.maxVisits = 80;
        params.numThreads = numThreads;
        params.useGraphSearch = useGraphSearch;
        params.useEvalCache = useGraphSearch;
        params.rootSymmetryPruning = true;
        params.visitCapContempt = 32;
        params.visitCapContemptPla = pla;
        Search search(params,nnEval,&logger,"root-reuse-equivalent-cap");
        BoardHistory hist(board,pla,Rules::getTrompTaylorish(),0,BoardHistoryModes(false,false));
        search.setPosition(pla,board,hist);
        search.runWholeSearch(pla);
        testAssert(!search.rootRestrictionReuseActive);
        SearchNode* root = search.rootNode;
        const VisitCapSnapshot* snapshot = root->visitCapSnapshot.load();
        testAssert(snapshot != NULL);
        const int64_t visits = search.getRootVisits();
        vector<int> zero(Board::MAX_ARR_SIZE,0);
        vector<int> inactive = zero;
        inactive[Location::ofString("D4",board)] = 1;
        auto setMask = [&](const vector<int>& active, const vector<int>& other, bool reuse) {
          search.setAvoidMoveUntilByLoc(pla == P_BLACK ? active : other,
                                       pla == P_WHITE ? active : other,reuse);
        };
        auto checkEquivalent = [&](const vector<int>& active, const vector<int>& other) {
          setMask(active,other,true);
          // Check before beginSearch as well: recreating an equivalent snapshot is not preservation.
          testAssert(search.rootNode == root);
          testAssert(root->visitCapSnapshot.load() == snapshot);
          testAssert(search.rootVisitCapStartVisits == 0);
          testAssert(!search.rootRestrictionReuseActive);
          testAssert(search.avoidMoveUntilByLocBlack == (pla == P_BLACK ? active : other));
          testAssert(search.avoidMoveUntilByLocWhite == (pla == P_WHITE ? active : other));
          search.runWholeSearch(pla);
          testAssert(search.getRootVisits() == visits); // maxVisits is still exhausted.
          testAssert(root->visitCapSnapshot.load() == snapshot);
          testAssert(search.rootSymmetryPruningEnabled());
          testAssert(search.rootSymmetries.size() == 8);
        };
        checkEquivalent(zero,{});
        checkEquivalent({},inactive);
        checkEquivalent(zero,zero);
        checkEquivalent({},{});
        // Default/legacy callers still clear when arrays change, even for equivalent support.
        setMask(zero,{},false);
        testAssert(search.rootNode == NULL);
        search.runWholeSearch(pla);
        // An inactive-color depth > 1 is not a no-op: it constrains a descendant.
        inactive[Location::ofString("D4",board)] = 2;
        setMask(zero,inactive,true);
        testAssert(search.rootNode == NULL);
        search.runWholeSearch(pla);
        setMask(zero,{},true);
        testAssert(search.rootNode == NULL);
      }
    }
  }
  // Once the visit budget is exhausted, hiding all allocated children falls back
  // to direct policy moves. Their selection indices no longer identify those children.
  for(Player pla: {P_BLACK,P_WHITE}) {
    for(bool useGraphSearch: {false,true}) {
      SearchParams params;
      params.maxVisits = 128;
      params.numThreads = 1;
      params.useGraphSearch = useGraphSearch;
      params.useEvalCache = useGraphSearch;
      params.rootSymmetryPruning = true;
      Search search(params,nnEval,&logger,"root-reuse-policy-fallback-pv");
      BoardHistory hist(board,pla,Rules::getTrompTaylorish(),0,BoardHistoryModes(false,false));
      search.setPosition(pla,board,hist);
      const Loc oldMove = Location::ofString("D4",board);
      auto allowOnly = [&](Loc move) {
        vector<int> mask(Board::MAX_ARR_SIZE,1);
        mask[move] = 0;
        search.setAvoidMoveUntilByLoc(pla == P_BLACK ? mask : vector<int>(),
                                     pla == P_WHITE ? mask : vector<int>(),true);
      };
      allowOnly(oldMove);
      search.runWholeSearch(pla);
      SearchNode* root = search.rootNode;
      ConstSearchNodeChildrenReference children = root->getChildren();
      testAssert(children.iterateAndCountChildren() == 1);
      testAssert(children[0].getMoveLoc() == oldMove);
      const SearchNode* oldChild = children[0].getIfAllocated();
      const int64_t rootVisits = search.getRootVisits();
      const int64_t oldEdgeVisits = children[0].getEdgeVisits();
      testAssert(rootVisits == params.maxVisits);
      vector<Loc> oldPV, scratchLocs;
      vector<int64_t> oldPVVisits, oldPVEdgeVisits;
      vector<double> scratchValues;
      search.appendPV(oldPV,oldPVVisits,oldPVEdgeVisits,scratchLocs,scratchValues,root,8);
      testAssert(oldPV.size() > 1 && oldPV[0] == oldMove);
      testAssert(oldPVVisits[0] > 0 && oldPVEdgeVisits[0] == oldEdgeVisits);

      for(Loc move: {Location::ofString("F6",board),Board::PASS_LOC,oldMove}) {
        allowOnly(move);
        search.runWholeSearch(pla);
        testAssert(search.rootNode == root && search.getRootVisits() == rootVisits);
        testAssert(root->getChildren().iterateAndCountChildren() == 1);
        testAssert(root->getChildren()[0].getIfAllocated() == oldChild);
        testAssert(root->getChildren()[0].getEdgeVisits() == oldEdgeVisits);
        testAssert(search.getChosenMoveLoc() == move);
        // Cover both the root/log PV and a PV requested for a particular move.
        for(bool specificMove: {false,true}) {
          vector<Loc> pv;
          vector<int64_t> visits, edgeVisits;
          if(specificMove)
            search.appendPVForMove(pv,visits,edgeVisits,scratchLocs,scratchValues,root,move,8);
          else
            search.appendPV(pv,visits,edgeVisits,scratchLocs,scratchValues,root,8);
          if(move == oldMove) {
            testAssert(pv == oldPV);
            testAssert(visits == oldPVVisits && edgeVisits == oldPVEdgeVisits);
          }
          else {
            testAssert(pv == vector<Loc>{move});
            testAssert(visits == vector<int64_t>{0} && edgeVisits == vector<int64_t>{0});
          }
        }
      }
    }
  }
  for(Player pla: {P_BLACK,P_WHITE}) {
    SearchParams params;
    params.maxVisits = 64;
    params.visitCapContempt = 32;
    params.visitCapContemptPla = pla;
    params.valueWeightExponent = 0.0;
    Search search(params,nnEval,&logger,"root-reuse-new-cap-support");
    BoardHistory hist(board,pla,Rules::getTrompTaylorish(),0,BoardHistoryModes(false,false));
    search.setPosition(pla,board,hist);
    Loc oldMove = Location::ofString("D4",board);
    Loc newMove = Location::ofString("F6",board);
    vector<int> mask(Board::MAX_ARR_SIZE,1);
    mask[oldMove] = 0;
    auto setMask = [&]() {
      search.setAvoidMoveUntilByLoc(pla == P_BLACK ? mask : vector<int>(),
                                   pla == P_WHITE ? mask : vector<int>(),true);
    };
    setMask();
    search.runWholeSearch(pla);
    SearchNode* retainedRoot = search.rootNode;
    SearchNode* retainedChild = retainedRoot->getChildren()[0].getIfAllocated();
    testAssert(retainedRoot->getChildren()[0].getMoveLoc() == oldMove);
    testAssert(retainedRoot->visitCapSnapshot.load() != NULL);
    int64_t retainedVisits = search.getRootVisits();
    mask[newMove] = 0;
    setMask();
    // maxVisits still includes retained visits. A mask change does not grant new search budget.
    search.runWholeSearch(pla);
    testAssert(search.getRootVisits() == retainedVisits);
    testAssert(search.rootNode == retainedRoot);
    testAssert(retainedRoot->getChildren()[0].getIfAllocated() == retainedChild);
    testAssert(retainedRoot->visitCapSnapshot.load() == NULL);
    // A high-policy new move must be eligible during the new cap interval. Controlled
    // policy removes dependence on the random NN-less evaluator's move preferences.
    float* policy = retainedRoot->getNNOutput()->getPolicyProbsMaybeNoised();
    policy[search.getPos(oldMove)] = 0.01f;
    policy[search.getPos(newMove)] = 0.99f;
    for(int i = 0; i<32; i++) {
      if(i == 8 || i == 16) {
        // No-op updates must not postpone an in-progress interval either. The second
        // update removes the other player's mask while the active mask stays identical.
        vector<int> inactive(Board::MAX_ARR_SIZE,0);
        if(i == 8)
          inactive[oldMove] = 1;
        search.setAvoidMoveUntilByLoc(pla == P_BLACK ? mask : inactive,
                                     pla == P_WHITE ? mask : inactive,true);
        testAssert(search.rootVisitCapStartVisits == retainedVisits);
      }
      if(i == 24)
        setMask(); // All-zero and empty inactive masks are also equivalent.
      SearchThread thread(0,search);
      testAssert(search.runSinglePlayout(thread,1e30));
      if(i < 31)
        testAssert(retainedRoot->visitCapSnapshot.load() == NULL);
    }
    const VisitCapSnapshot* snapshot = retainedRoot->visitCapSnapshot.load();
    testAssert(snapshot != NULL);
    testAssert(snapshot->getWeightFrac(search.getPos(newMove)) > 0.0);
    testAssert(search.getRootVisits() == retainedVisits + 32);
    testAssert(retainedRoot->getChildren()[0].getIfAllocated() == retainedChild);
    // maxPlayouts provides a fresh per-request budget when maxVisits is not restrictive.
    params.maxVisits = ((int64_t)1) << 50;
    params.maxPlayouts = 16;
    search.setParamsNoClearing(params);
    search.runWholeSearch(pla);
    testAssert(search.getRootVisits() == retainedVisits + 48);
    testAssert(retainedRoot->visitCapSnapshot.load() == snapshot);
    // A no-op after reformation preserves both the frozen snapshot and the epoch.
    vector<int> inactive(Board::MAX_ARR_SIZE,0);
    inactive[newMove] = 1;
    search.setAvoidMoveUntilByLoc(pla == P_BLACK ? mask : inactive,
                                 pla == P_WHITE ? mask : inactive,true);
    testAssert(retainedRoot->visitCapSnapshot.load() == snapshot);
    testAssert(search.rootVisitCapStartVisits == retainedVisits);
    testAssert(search.rootRestrictionReuseActive);
    testAssert(search.makeMove(oldMove,pla));
    testAssert(search.rootVisitCapStartVisits == 0);
    testAssert(!search.rootRestrictionReuseActive);
  }
  {
    SearchParams params;
    params.maxVisits = 200;
    params.useGraphSearch = false;
    params.useUncertainty = false;
    params.useNoisePruning = false;
    params.valueWeightExponent = 0.0;
    params.visitCapContempt = 32;
    params.visitCapContemptPla = P_BLACK;
    Search search(params,nnEval,&logger,"root-reuse-cap-distribution");
    BoardHistory hist(board,P_BLACK,Rules::getTrompTaylorish(),0,BoardHistoryModes(false,false));
    search.setPosition(P_BLACK,board,hist);
    search.runWholeSearch(P_BLACK);
    SearchNodeChildrenReference children = search.rootNode->getChildren();
    vector<int> indices;
    for(int i = 0; i<children.getCapacity() && children[i].getIfAllocated() != NULL; i++) {
      if(children[i].getMoveLoc() != Board::PASS_LOC)
        indices.push_back(i);
    }
    testAssert(indices.size() >= 3);
    int a = indices[0], b = indices[1], c = indices[2];
    SearchNode* hidden = children[a].getIfAllocated();
    hidden->stats.visits.store(10000);
    hidden->stats.weightSum.store(10000.0);
    hidden->stats.weightSqSum.store(10000.0);
    children[a].setEdgeVisits(10000);
    vector<int> mask(Board::MAX_ARR_SIZE,1);
    mask[children[b].getMoveLoc()] = 0;
    mask[children[c].getMoveLoc()] = 0;
    int64_t retainedVisits = search.getRootVisits();
    search.setAvoidMoveUntilByLoc(mask,{},true);
    //Changing the support discards the frozen root distribution, retaining every child.
    testAssert(search.rootNode->visitCapSnapshot.load() == NULL);
    search.beginSearch(false);
    testAssert(search.getRootVisits() == retainedVisits);
    testAssert(children[a].getEdgeVisits() == 10000);
    VisitCapSnapshot* snapshot = new VisitCapSnapshot();
    snapshot->entries.push_back({search.getPos(children[b].getMoveLoc()),0.9});
    snapshot->entries.push_back({search.getPos(children[c].getMoveLoc()),0.1});
    snapshot->finalize();
    delete search.rootNode->visitCapSnapshot.exchange(snapshot);
    //A hidden 10000-visit child must not cause B to monopolize deficits in this 9:1 cap.
    for(int i = 0; i<1000; i++) {
      SearchThread thread(0,search);
      testAssert(search.runSinglePlayout(thread,1e30));
    }
    double bWeight = children[b].getIfAllocated()->stats.getChildWeight(children[b].getEdgeVisits());
    double cWeight = children[c].getIfAllocated()->stats.getChildWeight(children[c].getEdgeVisits());
    testAssert(std::fabs(bWeight / (bWeight + cWeight) - 0.9) < 0.003);
    testAssert(children[a].getEdgeVisits() == 10000);
    search.setAvoidMoveUntilByLoc({}, {}, true);
    search.beginSearch(false);
    testAssert(children[a].getEdgeVisits() == 10000);
    testAssert(search.rootNode->stats.weightSum.load() >= 10000.0);
  }
  {
    SearchParams params;
    params.maxVisits = 1;
    params.useGraphSearch = false;
    params.useUncertainty = false;
    params.valueWeightExponent = 0.0;
    params.fillDameBeforePass = true;
    params.rootEndingBonusPoints = 0.0;
    Search search(params,nnEval,&logger,"root-reuse-territory-pass");
    BoardHistory hist(board,P_BLACK,Rules::parseRules("japanese"),0,BoardHistoryModes(false,false));
    search.setPosition(P_BLACK,board,hist);
    search.setAlwaysIncludeOwnerMap(true);
    search.runWholeSearch(P_BLACK);
    NNOutput* rootNN = search.rootNode->getNNOutput();
    testAssert(rootNN != NULL && rootNN->whiteOwnerMap != NULL);
    std::fill(rootNN->whiteOwnerMap,rootNN->whiteOwnerMap + 81,0.0f);
    SearchNodeChildrenReference children = search.rootNode->getChildren();
    Loc moves[3] = {Location::ofString("D4",board),Location::ofString("F6",board),Board::PASS_LOC};
    //The well-visited safe D4 justifies dame filling. F6 loses, so after excluding D4,
    //passing should be chosen. Synthetic leaf values make this rule independent of net noise.
    for(int i = 0; i<3; i++) {
      Hash128 key(0x524F4F5452455553ULL,(uint64_t)i+1);
      SearchNode* child = new SearchNode(P_WHITE,false,0,key);
      search.nodeTable->entries[search.nodeTable->getIndex(key.hash0)].insert({key,child});
      int64_t visits = i == 1 ? 100 : 1000;
      double utility = i == 1 ? 1.0 : 0.0;
      double score = i == 1 ? 10.0 : 0.0;
      child->stats.visits.store(visits);
      child->stats.weightSum.store((double)visits);
      child->stats.weightSqSum.store((double)visits);
      child->stats.utilityAvg.store(utility);
      child->stats.utilitySqAvg.store(utility * utility);
      child->stats.winLossValueAvg.store(utility);
      child->stats.scoreMeanAvg.store(score);
      child->stats.scoreMeanSqAvg.store(score * score);
      child->stats.leadAvg.store(score);
      children[i].store(child);
      children[i].setMoveLoc(moves[i]);
      children[i].setEdgeVisits(visits);
      rootNN->policyProbs[search.getPos(moves[i])] = 0.1f;
    }
    search.rootNode->stats.visits.store(2101);
    search.rootNode->stats.weightSum.store(2101.0);
    testAssert(search.getChosenMoveLoc() != Board::PASS_LOC);
    vector<int> mask(Board::MAX_ARR_SIZE,0);
    mask[moves[0]] = 1;
    search.setAvoidMoveUntilByLoc(mask,{},true);
    search.beginSearch(false);
    testAssert(search.getChosenMoveLoc() == Board::PASS_LOC);
    vector<AnalysisData> analysis;
    search.getAnalysisData(analysis,30,true,2,false);
    for(const AnalysisData& data: analysis)
      testAssert(data.move != moves[0]);
  }
  delete nnEval;
}


static void runRootReuseTimeCreditTests(const string& modelFile) {
  Logger logger(nullptr,false,false,false);
  NNEvaluator* nnEval = startNNEval(modelFile,logger,"root-reuse-time",9,9,0,true,false,false,true,false);
  for(Player pla: {P_BLACK,P_WHITE}) {
    for(int numThreads: {1,4}) {
      for(bool graph: {false,true}) {
        SearchParams params;
        params.maxPlayouts = 64;
        params.numThreads = numThreads;
        params.useGraphSearch = graph;
        params.useEvalCache = graph;
        params.rootSymmetryPruning = false;
        params.visitCapContempt = 16;
        params.visitCapContemptPla = pla;
        params.obviousMovesTimeFactor = 1.0;
        params.midgameTimeFactor = 1.0;
        params.overallocateTimeFactor = 1.0;
        Board board(9,9);
        BoardHistory hist(board,pla,Rules::getTrompTaylorish(),0,BoardHistoryModes(false,false));
        Loc a = Location::ofString("C3",board);
        Loc b = Location::ofString("F6",board);
        Loc c = Location::ofString("G7",board);
        auto maskFor = [&](const vector<Loc>& allowed) {
          vector<int> mask(Board::MAX_ARR_SIZE,1);
          for(Loc loc: allowed)
            mask[loc] = 0;
          return mask;
        };
        auto setMask = [&](Search& search, const vector<int>& active, const vector<int>& inactive) {
          search.setAvoidMoveUntilByLoc(pla == P_BLACK ? active : inactive,
                                       pla == P_WHITE ? active : inactive,true);
        };
        Search search(params,nnEval,&logger,"root-reuse-time-credit");
        search.setPosition(pla,board,hist);
        for(Loc loc: {a,b,c}) {
          setMask(search,maskFor({loc}),{});
          search.runWholeSearch(pla);
        }
        const auto oldMask = maskFor({a,b});
        setMask(search,oldMask,{});
        // Controlled work proportions: 60 on A, 20 on B, and 900 hidden on C.
        // The hidden work must neither dilute nor restore the current time credit.
        auto children = search.rootNode->getChildren();
        for(int i = 0; i<children.getCapacity() && children[i].getIfAllocated() != nullptr; i++) {
          Loc loc = children[i].getMoveLoc();
          testAssert(loc == a || loc == b || loc == c);
          children[i].setEdgeVisits(loc == a ? 60 : loc == b ? 20 : 900);
        }
        SearchNode* root = search.rootNode;
        int64_t visits = search.getRootVisits();
        auto checkTransition = [&](const vector<int>& next, double expected) {
          setMask(search,oldMask,{});
          search.effectiveSearchTimeCarriedOver = 8.0;
          setMask(search,next,{});
          testAssert(abs(search.effectiveSearchTimeCarriedOver - expected) < 1e-12);
          testAssert(search.rootNode == root && search.getRootVisits() == visits);
          testAssert(search.getChildForMove(root,a) != nullptr);
          testAssert(search.getChildForMove(root,b) != nullptr);
          testAssert(search.getChildForMove(root,c) != nullptr);
        };
        checkTransition(oldMask,8.0);
        checkTransition(maskFor({a}),6.0);
        checkTransition(maskFor({b,c}),2.0);
        checkTransition(maskFor({c}),0.0);
        checkTransition({},8.0);
        checkTransition(vector<int>(Board::MAX_ARR_SIZE,0),8.0);
        setMask(search,oldMask,{});
        search.effectiveSearchTimeCarriedOver = 8.0;
        setMask(search,oldMask,maskFor({c}));
        testAssert(search.effectiveSearchTimeCarriedOver == 8.0);
        setMask(search,maskFor({c}),{});
        testAssert(search.effectiveSearchTimeCarriedOver == 0.0);
        setMask(search,{},{});
        testAssert(search.effectiveSearchTimeCarriedOver == 0.0);
        search.effectiveSearchTimeCarriedOver = 8.0;
        setMask(search,vector<int>(Board::MAX_ARR_SIZE,0),{});
        testAssert(search.effectiveSearchTimeCarriedOver == 8.0);

        // Exercise time-control budgeting using a real retained tree, with deterministic
        // carried time instead of a wall-clock warmup. New candidates must get fresh time.
        for(double futile: {0.0,0.1}) {
          params.futileVisitsThreshold = futile;
          Search timed(params,nnEval,&logger,"root-reuse-timed-search");
          timed.setPosition(pla,board,hist);
          setMask(timed,maskFor({a}),{});
          timed.runWholeSearch(pla);
          int64_t before = timed.getRootVisits();
          timed.effectiveSearchTimeCarriedOver = 1.0;
          setMask(timed,maskFor({b,c}),{});
          testAssert(timed.effectiveSearchTimeCarriedOver == 0.0);
          // A generous wall-clock limit leaves the deterministic playout cap in charge.
          TimeControls tc = TimeControls::absoluteTime(1000.0);
          double minTime,recTime,maxTime;
          tc.getTime(board,hist,params.lagBuffer,minTime,recTime,maxTime);
          testAssert(recTime > 10.0 && recTime <= maxTime);
          std::function<void()> begun = [&]() { testAssert(timed.effectiveSearchTimeCarriedOver == 0.0); };
          timed.runWholeSearch(&begun,nullptr,false,tc,1.0);
          testAssert(timed.getRootVisits() > before + 2);
          testAssert(timed.lastSearchNumPlayouts <= params.maxPlayouts + numThreads - 1);
          testAssert(timed.getChildForMove(timed.rootNode,a) != nullptr);
          // Lifetime visit limits still stop immediately even after time credit is reset.
          params.maxVisits = timed.getRootVisits();
          timed.setParamsNoClearing(params);
          setMask(timed,maskFor({a}),{});
          timed.runWholeSearch(pla);
          testAssert(timed.lastSearchNumPlayouts == 0);
          params.maxVisits = SearchParams().maxVisits;
        }
        params.numThreads = 1;
        params.maxPlayouts = 1;
        Search unexpanded(params,nnEval,&logger,"root-reuse-time-unexpanded");
        unexpanded.setPosition(pla,board,hist);
        unexpanded.runWholeSearch(pla);
        testAssert(unexpanded.getRootVisits() == 1);
        unexpanded.effectiveSearchTimeCarriedOver = 1.0;
        setMask(unexpanded,maskFor({a}),{});
        testAssert(unexpanded.effectiveSearchTimeCarriedOver == 0.0);
      }
    }
  }
  delete nnEval;
}

static void runRootReuseFutilePruningTests(const string& modelFile) {
  Logger logger(nullptr,false,false,false);
  NNEvaluator* nnEval = startNNEval(modelFile,logger,"root-reuse-futile",9,9,0,true,false,false,true,false);
  Board board(9,9);
  // The last case must still prune: the allowed child itself has too many visits
  // for a new candidate to catch up within this request's budget.
  const pair<int,int> warmups[] = {{1,1},{10,1},{1,10}};
  for(Player pla: {P_BLACK,P_WHITE}) {
    for(bool useGraphSearch: {false,true}) {
      for(int numThreads: {1,4}) {
        for(double futileThreshold: {0.0,0.2}) {
          for(const auto& warmup: warmups) {
            SearchParams params;
            params.maxPlayouts = 32;
            params.numThreads = numThreads;
            params.useGraphSearch = useGraphSearch;
            params.rootSymmetryPruning = false;
            params.useNoisePruning = false;
            params.useUncertainty = false;
            params.valueWeightExponent = 0.0;
            params.futileVisitsThreshold = futileThreshold;
            Search search(params,nnEval,&logger,"root-reuse-futile");
            BoardHistory hist(board,pla,Rules::getTrompTaylorish(),0,BoardHistoryModes(false,false));
            search.setPosition(pla,board,hist);
            const Loc hiddenMove = Location::ofString("D4",board);
            const Loc keptMove = Location::ofString("F6",board);
            const Loc newMove = Location::ofString("C3",board);
            auto allow = [&](const vector<Loc>& moves) {
              vector<int> mask(Board::MAX_ARR_SIZE,1);
              for(Loc move: moves)
                mask[move] = 0;
              search.setAvoidMoveUntilByLoc(pla == P_BLACK ? mask : vector<int>(),
                                           pla == P_WHITE ? mask : vector<int>(),true);
            };
            auto runBounded = [&]() {
              int64_t before = search.getRootVisits();
              search.runWholeSearch(pla);
              testAssert(search.lastSearchNumPlayouts >= params.maxPlayouts);
              testAssert(search.lastSearchNumPlayouts <= params.maxPlayouts + numThreads - 1);
              testAssert(search.getRootVisits() == before + search.lastSearchNumPlayouts);
            };
            auto edgeVisits = [&](Loc move) {
              auto children = search.rootNode->getChildren();
              for(int i = 0; i<children.getCapacity() && children[i].getIfAllocated() != NULL; i++) {
                if(children[i].getMoveLoc() == move)
                  return children[i].getEdgeVisits();
              }
              return (int64_t)0;
            };
            allow({hiddenMove});
            for(int i = 0; i<warmup.first; i++)
              runBounded();
            SearchNode* retainedRoot = search.rootNode;
            const int64_t hiddenVisits = edgeVisits(hiddenMove);
            allow({keptMove});
            for(int i = 0; i<warmup.second; i++)
              runBounded();
            testAssert(search.rootNode == retainedRoot);
            testAssert(edgeVisits(hiddenMove) == hiddenVisits);
            const int64_t keptVisits = edgeVisits(keptMove);
            allow({keptMove,newMove});
            search.beginSearch(false);
            // Make the new candidate clearly preferable without depending on the
            // NN-less evaluator's random policy. Visits and weights remain real.
            float* policy = retainedRoot->getNNOutput()->getPolicyProbsMaybeNoised();
            const vector<float> originalPolicy(policy,policy + search.policySize);
            for(int i = 0; i<search.policySize; i++)
              if(policy[i] >= 0)
                policy[i] = 0.0f;
            policy[search.getPos(keptMove)] = 0.01f;
            policy[search.getPos(newMove)] = 0.99f;
            runBounded();
            testAssert(search.rootNode == retainedRoot);
            testAssert(edgeVisits(hiddenMove) == hiddenVisits);
            testAssert(edgeVisits(keptMove) >= keptVisits);
            if(futileThreshold > 0.0 && warmup.second == 10)
              testAssert(edgeVisits(newMove) == 0);
            else
              testAssert(edgeVisits(newMove) > 0);
            std::copy(originalPolicy.begin(),originalPolicy.end(),retainedRoot->getNNOutput()->getPolicyProbsMaybeNoised());
            // Clearing the mask restores the hidden child without losing its visits.
            search.setAvoidMoveUntilByLoc({}, {}, true);
            const int64_t visits = search.getRootVisits();
            search.beginSearch(false);
            testAssert(search.rootNode == retainedRoot && search.getRootVisits() == visits);
            testAssert(edgeVisits(hiddenMove) == hiddenVisits);
            testAssert(!search.isReuseExcludedRootMove(hiddenMove));
          }
        }
      }
    }
  }
  delete nnEval;
}

static void runRootReuseEvalCacheTests(const string& modelFile) {
  Logger logger(nullptr,false,false,false);
  NNEvaluator* nnEval = startNNEval(modelFile,logger,"root-reuse-cache",9,9,0,true,false,false,true,false);
  for(Player pla: {P_BLACK,P_WHITE}) {
    for(bool reuse: {true,false}) {
      for(bool hasPrior: {true,false}) {
        SearchParams params;
        params.maxPlayouts = 64;
        params.numThreads = 1;
        params.useGraphSearch = true;
        params.useEvalCache = true;
        params.evalCacheMinVisits = 8;
        params.rootSymmetryPruning = false;
        params.useNoisePruning = false;
        params.useUncertainty = false;
        params.valueWeightExponent = 0.0;
        Search search(params,nnEval,&logger,"root-reuse-cache");
        Board base(9,9);
        BoardHistory baseHist(base,getOpp(pla),Rules::getTrompTaylorish(),0,BoardHistoryModes(false,false));
        Board board = base;
        BoardHistory hist = baseHist;
        const Loc entryMove = Location::ofString("D4",board);
        hist.makeBoardMoveAssumeLegal(board,entryMove,getOpp(pla),NULL);
        search.setPosition(pla,board,hist);
        const Loc hiddenMove = Location::ofString("F6",board);
        const Loc newMove = Location::ofString("C3",board);
        vector<int> inactiveMask(Board::MAX_ARR_SIZE,0);
        inactiveMask[Board::PASS_LOC] = 1;
        auto setMask = [&](const vector<int>& mask, bool retain) {
          search.setAvoidMoveUntilByLoc(pla == P_BLACK ? mask : inactiveMask,
                                       pla == P_WHITE ? mask : inactiveMask,retain);
        };
        vector<int> mask(Board::MAX_ARR_SIZE,1);
        mask[hiddenMove] = 0;
        setMask(mask,true);
        search.runWholeSearch(pla);
        const Hash128 key = search.rootGraphHash ^ search.evalCacheParamsHash;
        // An unrestricted root must still record its aggregate, even with an
        // inactive-color restriction and a sticky root-reuse flag.
        std::function<bool()> stopNow = []() noexcept { return true; };
        if(hasPrior) {
          setMask({},true);
          search.runWholeSearch(pla,&stopNow);
        }
        else
          search.evalCache->clear();
        auto prior = search.evalCache->find(key);
        testAssert(hasPrior ? prior != nullptr && prior->cacheWeight > 0 : prior == nullptr);
        const int64_t retainedVisits = search.getRootVisits();
        mask[hiddenMove] = 1;
        mask[newMove] = 0;
        setMask(mask,reuse);
        std::function<bool()> stopAfterOne = [&]() { return search.getRootVisits() >= 1; };
        search.runWholeSearch(pla,&stopAfterOne);
        testAssert(search.lastSearchNumPlayouts == (reuse ? 0 : 1));
        testAssert(search.getRootVisits() == (reuse ? retainedVisits : 1));
        auto checkAggregate = [&]() {
          auto entry = search.evalCache->find(key);
          if(hasPrior) {
            testAssert(entry != nullptr);
            testAssert(entry->cacheWeight == prior->cacheWeight);
            testAssert(entry->avgWinLoss == prior->avgWinLoss);
            testAssert(entry->avgNoResult == prior->avgNoResult);
            testAssert(entry->avgScoreMean == prior->avgScoreMean);
            testAssert(entry->avgLead == prior->avgLead);
          }
          else
            testAssert(entry == nullptr || entry->cacheWeight == 0.0f);
        };
        checkAggregate();
        // New work under the restriction may add valid child evaluations, but
        // cannot publish the restricted root aggregate under the ordinary key.
        search.runWholeSearch(pla);
        checkAggregate();
        auto entry = search.evalCache->find(key);
        testAssert(entry != nullptr && contains(entry->firstExploreEvals,newMove));
        testAssert(entry->firstExploreEvals.at(newMove).cacheWeight >= params.evalCacheMinVisits);
        const SearchNode* newChild = search.getChildForMove(search.rootNode,newMove);
        auto childEntry = search.evalCache->find(newChild->graphHash ^ search.evalCacheParamsHash);
        testAssert(childEntry != nullptr && childEntry->cacheWeight > 0);

        // Reach the same position below another root and consume the shared cache
        // through normal NN initialization, rather than only inspecting its record.
        Search consumer(params,nnEval,&logger,"root-reuse-cache-consumer");
        consumer.setExternalEvalCache(search.evalCache);
        consumer.setPosition(getOpp(pla),base,baseHist);
        vector<int> entryMask(Board::MAX_ARR_SIZE,1);
        entryMask[entryMove] = 0;
        consumer.setAvoidMoveUntilByLoc(pla == P_WHITE ? entryMask : vector<int>(),
                                       pla == P_BLACK ? entryMask : vector<int>());
        std::function<bool()> stopAfterTwo = [&]() { return consumer.getRootVisits() >= 2; };
        consumer.runWholeSearch(getOpp(pla),&stopAfterTwo);
        const SearchNode* child = consumer.getChildForMove(consumer.rootNode,entryMove);
        testAssert(child != nullptr && child->evalCacheEntry == entry);
        double rawWinLoss = child->getNNOutput()->whiteWinProb - child->getNNOutput()->whiteLossProb;
        double winLoss = child->stats.winLossValueAvg.load();
        if(hasPrior) {
          testAssert(abs(rawWinLoss - prior->avgWinLoss) > 1e-6);
          testAssert(abs(winLoss - prior->avgWinLoss) < abs(rawWinLoss - prior->avgWinLoss));
        }
        else
          testAssert(abs(winLoss - rawWinLoss) < 1e-6);

        // Empty and all-zero active masks both restore aggregate recording.
        for(bool emptyMask: {false,true}) {
          setMask(emptyMask ? vector<int>() : vector<int>(Board::MAX_ARR_SIZE,0),true);
          search.runWholeSearch(pla,&stopNow);
          auto restored = search.evalCache->find(key);
          testAssert(restored != nullptr && restored->cacheWeight == search.getRootVisits());
          testAssert(restored->avgWinLoss == (float)search.rootNode->stats.winLossValueAvg.load());
        }
      }
    }
  }
  delete nnEval;
}

static void runDeepRestrictionEvalCacheTests(const string& modelFile) {
  Logger logger(nullptr,false,false,false);
  NNEvaluator* nnEval = startNNEval(modelFile,logger,"deep-restriction-cache",9,9,0,true,false,false,true,false);
  SearchParams params;
  params.maxPlayouts = 64;
  params.numThreads = 1;
  params.useGraphSearch = true;
  params.useEvalCache = true;
  params.evalCacheMinVisits = 8;
  params.rootSymmetryPruning = false;
  params.useNoisePruning = false;
  params.useUncertainty = false;
  params.valueWeightExponent = 0.0;
  auto setMasks = [](Search& search, Player pla, const vector<int>& active, const vector<int>& other) {
    search.setAvoidMoveUntilByLoc(pla == P_BLACK ? active : other,
                                 pla == P_WHITE ? active : other,true);
  };
  for(Player pla: {P_BLACK,P_WHITE}) {
    Board board(9,9);
    BoardHistory hist(board,getOpp(pla),Rules::getTrompTaylorish(),0,BoardHistoryModes(false,false));
    const Loc occupiedMove = Location::ofString("D4",board);
    const Loc rootMove = Location::ofString("F6",board);
    const Loc replyMove = Location::ofString("C3",board);
    hist.makeBoardMoveAssumeLegal(board,occupiedMove,getOpp(pla),NULL);
    vector<int> rootOnlyMask(Board::MAX_ARR_SIZE,1);
    rootOnlyMask[rootMove] = 0;
    struct RestrictionCase { int activeDepth; int otherDepth; Loc move; };
    const RestrictionCase cases[] = {
      {1,2,replyMove}, {3,0,replyMove}, {4,4,Location::ofString("E5",board)}, {1,1,replyMove}
    };
    for(const RestrictionCase& restriction: cases) {
      const bool deep = restriction.activeDepth > 1 || restriction.otherDepth > 1;
      vector<int> active = rootOnlyMask;
      active[restriction.move] = restriction.activeDepth;
      vector<int> other(Board::MAX_ARR_SIZE,0);
      other[restriction.move] = restriction.otherDepth;
      for(bool hasPrior: {true,false}) {
        Search producer(params,nnEval,&logger,"deep-cache-producer");
        producer.setPosition(pla,board,hist);
        setMasks(producer,pla,rootOnlyMask,{});
        producer.runWholeSearch(pla);
        const SearchNode* produced = producer.getChildForMove(producer.rootNode,rootMove);
        testAssert(produced != nullptr);
        const Hash128 rootKey = producer.rootGraphHash ^ producer.evalCacheParamsHash;
        const Hash128 childKey = produced->graphHash ^ producer.evalCacheParamsHash;
        // Also seed an unrestricted aggregate without changing the searched child.
        producer.setAvoidMoveUntilByLoc({}, {}, true);
        std::function<bool()> stopNow = []() noexcept { return true; };
        producer.runWholeSearch(pla,&stopNow);
        auto priorRoot = producer.evalCache->find(rootKey);
        auto priorChild = producer.evalCache->find(childKey);
        testAssert(priorRoot != nullptr && priorRoot->cacheWeight >= params.evalCacheMinVisits);
        testAssert(priorRoot->firstExploreEvals.count(rootMove) == 1);
        testAssert(priorChild != nullptr && priorChild->cacheWeight >= params.evalCacheMinVisits);
        auto cache = hasPrior ? producer.evalCache : std::make_shared<EvalCacheTable>(1);
        const auto originalEntries = cache->entries;

        Search search(params,nnEval,&logger,"deep-cache-consumer");
        search.setExternalEvalCache(cache);
        search.setPosition(pla,board,hist);
        setMasks(search,pla,active,other);
        std::function<bool()> stopAfterTwo = [&]() { return search.getRootVisits() >= 2; };
        search.runWholeSearch(pla,&stopAfterTwo);
        const SearchNode* child = search.getChildForMove(search.rootNode,rootMove);
        testAssert(child != nullptr && child->stats.visits.load() == 1);
        double raw = child->getNNOutput()->whiteWinProb - child->getNNOutput()->whiteLossProb;
        double used = child->stats.winLossValueAvg.load();
        if(deep) {
          if(hasPrior)
            testAssert(abs(raw - priorChild->avgWinLoss) > 1e-6);
          // A real first visit must use its NN value, not an unrestricted cached aggregate.
          testAssert(abs(used - raw) < 1e-6);
          testAssert(search.rootNode->evalCacheEntry == nullptr && child->evalCacheEntry == nullptr);
        }
        else {
          testAssert(search.rootNode->evalCacheEntry == (hasPrior ? priorRoot : nullptr));
          testAssert(child->evalCacheEntry == (hasPrior ? priorChild : nullptr));
          if(hasPrior)
            testAssert(abs(used - priorChild->avgWinLoss) < abs(raw - priorChild->avgWinLoss));
          else
            testAssert(abs(used - raw) < 1e-6);
        }
        search.runWholeSearch(pla);
        child = search.getChildForMove(search.rootNode,rootMove);
        testAssert(child != nullptr && child->stats.visits.load() >= params.evalCacheMinVisits);
        if(deep) {
          // No aggregate, first-explore hint, or unrelated shared entry may be replaced or added.
          testAssert(cache->entries == originalEntries);
          search.setAvoidMoveUntilByLoc({}, {}, true);
          testAssert(search.getRootVisits() == 0);
          search.beginSearch(false);
          testAssert(search.rootNode->evalCacheEntry == (hasPrior ? priorRoot : nullptr));
          setMasks(search,pla,rootOnlyMask,{});
          search.runWholeSearch(pla,&stopAfterTwo);
          child = search.getChildForMove(search.rootNode,rootMove);
          testAssert(child != nullptr && child->evalCacheEntry == (hasPrior ? priorChild : nullptr));
          testAssert(cache->entries == originalEntries);
          // Build the restricted tree again to exercise the separate makeMove reset boundary.
          setMasks(search,pla,active,other);
          search.runWholeSearch(pla);
          child = search.getChildForMove(search.rootNode,rootMove);
          testAssert(child != nullptr && child->stats.visits.load() >= params.evalCacheMinVisits);
          testAssert(cache->entries == originalEntries);
        }
        else {
          auto rootEntry = cache->find(rootKey);
          testAssert(rootEntry != nullptr && rootEntry->firstExploreEvals.count(rootMove) == 1);
          auto childEntry = cache->find(childKey);
          testAssert(childEntry != nullptr && childEntry->cacheWeight >= params.evalCacheMinVisits);
        }

        const int64_t childVisits = child->stats.visits.load();
        const int64_t rootVisits = search.getRootVisits();
        testAssert(!search.makeMove(occupiedMove,pla));
        testAssert(search.getRootVisits() == rootVisits);
        testAssert(search.makeMove(rootMove,pla));
        testAssert(search.getRootVisits() == (deep ? 0 : childVisits));
        if(deep)
          testAssert(cache->entries == originalEntries);

        vector<int> replyMask(Board::MAX_ARR_SIZE,1);
        replyMask[replyMove] = 0;
        setMasks(search,getOpp(pla),replyMask,{});
        search.runWholeSearch(getOpp(pla));
        auto restoredRoot = cache->find(search.rootGraphHash ^ search.evalCacheParamsHash);
        testAssert(restoredRoot != nullptr && restoredRoot->firstExploreEvals.count(replyMove) == 1);
        const SearchNode* reply = search.getChildForMove(search.rootNode,replyMove);
        testAssert(reply != nullptr);
        auto restoredChild = cache->find(reply->graphHash ^ search.evalCacheParamsHash);
        testAssert(restoredChild != nullptr && restoredChild->cacheWeight >= params.evalCacheMinVisits);
      }
    }
    Search privateCacheSearch(params,nnEval,&logger,"deep-private-cache");
    privateCacheSearch.setPosition(pla,board,hist);
    vector<int> deepOther(Board::MAX_ARR_SIZE,0);
    deepOther[replyMove] = 2;
    setMasks(privateCacheSearch,pla,rootOnlyMask,deepOther);
    privateCacheSearch.runWholeSearch(pla);
    testAssert(privateCacheSearch.evalCache == nullptr);
    privateCacheSearch.setAvoidMoveUntilByLoc({}, {}, true);
    testAssert(privateCacheSearch.getRootVisits() == 0);
    setMasks(privateCacheSearch,pla,rootOnlyMask,{});
    privateCacheSearch.runWholeSearch(pla);
    testAssert(privateCacheSearch.evalCache != nullptr);
    auto rootEntry = privateCacheSearch.evalCache->find(privateCacheSearch.rootGraphHash ^ privateCacheSearch.evalCacheParamsHash);
    testAssert(rootEntry != nullptr && rootEntry->firstExploreEvals.count(rootMove) == 1);
    const SearchNode* child = privateCacheSearch.getChildForMove(privateCacheSearch.rootNode,rootMove);
    testAssert(child != nullptr);
    auto childEntry = privateCacheSearch.evalCache->find(child->graphHash ^ privateCacheSearch.evalCacheParamsHash);
    testAssert(childEntry != nullptr && childEntry->cacheWeight >= params.evalCacheMinVisits);
    privateCacheSearch.clearSearch();
    std::function<bool()> stopAfterTwo = [&]() { return privateCacheSearch.getRootVisits() >= 2; };
    privateCacheSearch.runWholeSearch(pla,&stopAfterTwo);
    child = privateCacheSearch.getChildForMove(privateCacheSearch.rootNode,rootMove);
    testAssert(child != nullptr && child->evalCacheEntry == childEntry);
  }
  delete nnEval;
}

static void runEvalCachePDAContextTests(const string& modelFile) {
  Logger logger(nullptr,false,false,false);
  NNEvaluator* nnEval = startNNEval(modelFile,logger,"pda-cache-context",9,9,0,true,false,false,true,false);
  for(Player pla: {P_BLACK,P_WHITE}) {
    for(double pda: {0.0,3.0,-3.0}) {
      for(Player fixedPla: {C_EMPTY,pla,getOpp(pla)}) {
        SearchParams params;
        params.maxPlayouts = 128;
        params.numThreads = 1;
        params.useGraphSearch = true;
        params.useEvalCache = true;
        params.evalCacheMinVisits = 4;
        params.rootSymmetryPruning = false;
        params.useNoisePruning = false;
        params.useUncertainty = false;
        params.valueWeightExponent = 0.0;
        params.playoutDoublingAdvantage = pda;
        params.playoutDoublingAdvantagePla = fixedPla;
        Board board(9,9);
        BoardHistory hist(board,getOpp(pla),Rules::getTrompTaylorish(),0,BoardHistoryModes(false,false));
        hist.makeBoardMoveAssumeLegal(board,Location::ofString("D4",board),getOpp(pla),NULL);
        const Loc move = Location::ofString("F6",board);
        vector<int> mask(Board::MAX_ARR_SIZE,1);
        mask[move] = 0;
        auto restrictRoot = [&](Search& search, Player rootPla, const vector<int>& active) {
          search.setAvoidMoveUntilByLoc(rootPla == P_BLACK ? active : vector<int>(),
                                       rootPla == P_WHITE ? active : vector<int>());
        };
        Search producer(params,nnEval,&logger,"pda-cache-producer");
        producer.setPosition(pla,board,hist);
        restrictRoot(producer,pla,mask);
        producer.runWholeSearch(pla);
        const SearchNode* produced = producer.getChildForMove(producer.rootNode,move);
        testAssert(produced != nullptr);
        const Hash128 key = produced->graphHash ^ producer.evalCacheParamsHash;
        auto entry = producer.evalCache->find(key);
        auto rootEntry = producer.evalCache->find(producer.rootGraphHash ^ producer.evalCacheParamsHash);
        testAssert(entry != nullptr && entry->cacheWeight > 0);
        testAssert(rootEntry != nullptr && rootEntry->firstExploreEvals.count(move) == 1);

        for(bool pondering: {false,true}) {
          for(bool shared: {false,true}) {
            Search consumer(params,nnEval,&logger,"pda-cache-consumer");
            if(shared)
              consumer.setExternalEvalCache(producer.evalCache);
            consumer.setPosition(pla,board,hist);
            restrictRoot(consumer,pla,mask);
            std::function<bool()> stop = [&]() { return consumer.getRootVisits() >= 2; };
            consumer.runWholeSearch(pla,pondering,&stop);
            const SearchNode* child = consumer.getChildForMove(consumer.rootNode,move);
            testAssert(child != nullptr && child->stats.visits.load() == 1);
            bool compatible = pda == 0 || fixedPla != C_EMPTY || !pondering;
            testAssert((consumer.evalCacheParamsHash == producer.evalCacheParamsHash) == compatible);
            // Cover both aggregate consumption below root and first-explore hints at root.
            testAssert(child->evalCacheEntry == (shared && compatible ? entry : nullptr));
            testAssert(consumer.rootNode->evalCacheEntry == (shared && compatible ? rootEntry : nullptr));
            double raw = child->getNNOutput()->whiteWinProb - child->getNNOutput()->whiteLossProb;
            double used = child->stats.winLossValueAvg.load();
            if(!shared || !compatible)
              testAssert(abs(used - raw) < 1e-6);
            else
              testAssert(abs(used - entry->avgWinLoss) <= abs(raw - entry->avgWinLoss) + 1e-6);
            testAssert(producer.evalCache->find(key) == entry);
          }
        }

        // The same Search must also reject the old context after a normal move.
        auto replies = produced->getChildren();
        Loc reply = Board::NULL_LOC;
        std::shared_ptr<EvalCacheEntry> replyEntry;
        for(int i = 0; i<replies.getCapacity() && replies[i].getIfAllocated() != nullptr; i++) {
          const SearchNode* grandchild = replies[i].getIfAllocated();
          auto candidate = producer.evalCache->find(grandchild->graphHash ^ producer.evalCacheParamsHash);
          if(candidate != nullptr && candidate->cacheWeight > 0) {
            reply = replies[i].getMoveLoc();
            replyEntry = candidate;
            break;
          }
        }
        testAssert(reply != Board::NULL_LOC);
        testAssert(producer.makeMove(move,pla));
        vector<int> replyMask(Board::MAX_ARR_SIZE,1);
        replyMask[reply] = 0;
        restrictRoot(producer,getOpp(pla),replyMask);
        std::function<bool()> stop = [&]() { return producer.getRootVisits() >= 2; };
        producer.runWholeSearch(getOpp(pla),&stop);
        const SearchNode* child = producer.getChildForMove(producer.rootNode,reply);
        testAssert(child != nullptr && child->stats.visits.load() == 1);
        bool compatible = pda == 0 || fixedPla != C_EMPTY;
        testAssert(child->evalCacheEntry == (compatible ? replyEntry : nullptr));
        if(!compatible) {
          double raw = child->getNNOutput()->whiteWinProb - child->getNNOutput()->whiteLossProb;
          testAssert(abs(child->stats.winLossValueAvg.load() - raw) < 1e-6);
        }
      }
    }
  }
  delete nnEval;
}

//Exercise the actual auxiliary searches, with visit-driven interruption rather than wall-clock sleeps.
//A completed control must reach ownership, after-pass, and after-move searches, so the interruption
//cases cannot pass merely because the friendly-pass eligibility checks rejected the position.
static void runFriendlyPassInterruptionTests(const string& modelFile) {
  Logger logger(nullptr,false,false,false);
  std::unique_ptr<NNEvaluator> nnEval(startNNEval(modelFile,logger,"friendly-pass-interruption",9,9,0,true,false,false,true,false));
  SearchParams params = SearchParams::forTestsV1();
  params.numThreads = 1;
  params.maxVisits = 24;
  params.maxPlayouts = 24;
  params.searchFactorAfterOnePass = 0.75;
  params.searchFactorAfterTwoPass = 0.5;
  params.playoutDoublingAdvantage = 0.5;
  params.playoutDoublingAdvantagePla = P_WHITE;
  const int64_t auxiliaryVisits = 32;

  auto runCase = [&](Player pla, bool includeOwnerMap, int stopStage, bool throwFromSearch) {
    Board board(9,9);
    BoardHistory hist(board,getOpp(pla),Rules::parseRules("Chinese"),0,Search::resolveHistoryModes(params,nnEval.get()));
    hist.setInitialTurnNumber(37);
    hist.makeBoardMoveAssumeLegal(board,Board::PASS_LOC,getOpp(pla),NULL);
    const Loc originalMove = Location::getLoc(4,4,board.x_size);
    Search search(params,nnEval.get(),&logger,"friendly-pass-interruption");
    search.setPosition(pla,board,hist);
    search.setAlwaysIncludeOwnerMap(includeOwnerMap);
    search.runWholeSearch(pla);
    testAssert(search.isLegalStrict(originalMove,pla));
    testAssert(hist.passWouldEndPhase(board,pla));
    const int64_t searchesBefore = search.numSearchesBegun;
    SearchNode* originalRoot = search.rootNode;
    const int64_t visitsBefore = search.getRootVisits();
    ostringstream historyBefore;
    hist.printDebugInfo(historyBefore,board);

    auto checkRestored = [&]() {
      testAssert(search.getRootPla() == pla);
      testAssert(search.getRootBoard().isEqualForTesting(board));
      testAssert(search.searchParams == params);
      testAssert(search.alwaysIncludeOwnerMap == includeOwnerMap);
      const BoardHistory& restored = search.getRootHist();
      ostringstream historyAfter;
      restored.printDebugInfo(historyAfter,search.getRootBoard());
      testAssert(historyAfter.str() == historyBefore.str());
      testAssert(restored.initialTurnNumber == hist.initialTurnNumber);
      testAssert(restored.modes == hist.modes);
      testAssert(restored.koHashHistory == hist.koHashHistory);
      testAssert(restored.preventEncoreHistory == hist.preventEncoreHistory);
      testAssert(restored.moveHistory.size() == hist.moveHistory.size());
      for(size_t i = 0; i<hist.moveHistory.size(); i++) {
        testAssert(restored.moveHistory[i].loc == hist.moveHistory[i].loc);
        testAssert(restored.moveHistory[i].pla == hist.moveHistory[i].pla);
      }
      for(int i = 0; i<BoardHistory::NUM_RECENT_BOARDS; i++)
        testAssert(restored.getRecentBoard(i).isEqualForTesting(hist.getRecentBoard(i)));
      testAssert(search.isLegalStrict(originalMove,pla));
    };

    std::atomic<bool> interrupted(stopStage == 0);
    int64_t visitsWhenInterrupted = -1;
    //The fixture deliberately uses one search thread. Root visits advance only between calls
    //to this predicate, which makes an interruption at two visits reproducible.
    std::function<bool()> shouldStop = [&]() {
      if(interrupted.load())
        return true;
      if(stopStage > 0 && search.numSearchesBegun - searchesBefore == stopStage && search.getRootVisits() >= 2) {
        visitsWhenInterrupted = search.getRootVisits();
        interrupted.store(true);
        if(throwFromSearch)
          throw StringError("friendly-pass test interruption");
        return true;
      }
      return false;
    };

    Loc result = Board::NULL_LOC;
    bool caught = false;
    try {
      result = PlayUtils::maybeFriendlyPass(
        enabled_t::False,includeOwnerMap ? enabled_t::Auto : enabled_t::True,
        pla,originalMove,&search,auxiliaryVisits,&shouldStop
      );
    }
    catch(const StringError& error) {
      testAssert(throwFromSearch && string(error.what()) == "friendly-pass test interruption");
      caught = true;
    }
    testAssert(caught == throwFromSearch);
    checkRestored();
    if(stopStage < 0) {
      testAssert(!interrupted.load());
      testAssert(search.numSearchesBegun == searchesBefore + 3);
      testAssert(result == originalMove || result == Board::PASS_LOC);
    }
    else {
      testAssert(interrupted.load());
      testAssert(search.numSearchesBegun == searchesBefore + stopStage);
      if(!throwFromSearch)
        testAssert(result == originalMove);
      if(stopStage == 0) {
        testAssert(search.rootNode == originalRoot);
        testAssert(search.getRootVisits() == visitsBefore);
      }
      else {
        //If only a stage-boundary check received the predicate, it would see all 32 visits.
        testAssert(visitsWhenInterrupted == 2 && visitsWhenInterrupted < auxiliaryVisits);
      }
    }
    //Restoration must leave the same Search usable for the next request, including after
    //the after-pass search temporarily installed a game-ending position.
    search.runWholeSearch(pla);
    testAssert(search.isLegalStrict(search.getChosenMoveLoc(),pla));
    checkRestored();
  };

  for(Player pla: {P_BLACK,P_WHITE})
    for(bool includeOwnerMap: {false,true})
      for(int stopStage: {-1,0,1,2,3})
        runCase(pla,includeOwnerMap,stopStage,false);
  // With exactly one search thread, an exception unwinds directly to this caller.
  // Verify restoration of the comparison position on that path.
  testAssert(params.numThreads == 1);
  runCase(P_WHITE,false,2,true);

  //Unchanged applicability gates must not discard a usable main-search tree or do extra work.
  Board board(9,9);
  const Player pla = P_WHITE;
  BoardHistory hist(board,P_BLACK,Rules::parseRules("Chinese"),0,Search::resolveHistoryModes(params,nnEval.get()));
  hist.makeBoardMoveAssumeLegal(board,Board::PASS_LOC,P_BLACK,NULL);
  const Loc originalMove = Location::getLoc(4,4,board.x_size);
  vector<int> avoid(Board::MAX_ARR_SIZE,0);
  avoid[Location::getLoc(0,0,board.x_size)] = 1;
  auto checkSkipped = [&](enabled_t cleanup, enabled_t friendly, Loc move, const BoardHistory& positionHist, int stopOnCheck = 0) {
    Search search(params,nnEval.get(),&logger,"friendly-pass-skipped");
    search.setPosition(pla,board,positionHist);
    search.setAvoidMoveUntilByLoc({},avoid);
    search.runWholeSearch(pla);
    SearchNode* root = search.rootNode;
    const int64_t visits = search.getRootVisits();
    const int64_t searches = search.numSearchesBegun;
    int checks = 0;
    std::function<bool()> shouldStop = [&]() noexcept { return stopOnCheck > 0 && ++checks >= stopOnCheck; };
    testAssert(PlayUtils::maybeFriendlyPass(cleanup,friendly,pla,move,&search,auxiliaryVisits,&shouldStop) == move);
    testAssert(checks >= stopOnCheck);
    testAssert(search.numSearchesBegun == searches);
    testAssert(search.rootNode == root && search.getRootVisits() == visits);
    testAssert(search.avoidMoveUntilByLocWhite == avoid);
    testAssert(search.getRootBoard().isEqualForTesting(board));
    testAssert(search.searchParams == params && !search.alwaysIncludeOwnerMap);
  };
  // Expire after eligibility is checked but before the ownership search changes the bot.
  checkSkipped(enabled_t::False,enabled_t::True,originalMove,hist,2);
  checkSkipped(enabled_t::False,enabled_t::False,originalMove,hist);
  checkSkipped(enabled_t::True,enabled_t::True,originalMove,hist);
  checkSkipped(enabled_t::False,enabled_t::True,Board::PASS_LOC,hist);
  BoardHistory noOpponentPass(board,pla,Rules::parseRules("Chinese"),0,Search::resolveHistoryModes(params,nnEval.get()));
  checkSkipped(enabled_t::False,enabled_t::True,originalMove,noOpponentPass);
  BoardHistory noFriendlyRules = hist;
  noFriendlyRules.rules.friendlyPassOk = false;
  checkSkipped(enabled_t::False,enabled_t::Auto,originalMove,noFriendlyRules);
  BoardHistory territoryHist(board,P_BLACK,Rules::parseRules("Japanese"),0,Search::resolveHistoryModes(params,nnEval.get()));
  territoryHist.makeBoardMoveAssumeLegal(board,Board::PASS_LOC,P_BLACK,NULL);
  checkSkipped(enabled_t::False,enabled_t::True,originalMove,territoryHist);
  // The root restriction also covers the reported move. When it excludes pass for the player
  // to move, keep the searched move without any auxiliary search.
  avoid[Board::PASS_LOC] = 1;
  checkSkipped(enabled_t::False,enabled_t::True,originalMove,hist);
  checkSkipped(enabled_t::False,enabled_t::Auto,originalMove,hist);
  avoid[Board::PASS_LOC] = 0;

  // setPosition clears the main search's move restrictions. Use that boundary to stop
  // after ownership setup, before runWholeSearch can evaluate a new root.
  // The opponent's pass restriction does not apply to the player to move, so it still proceeds.
  vector<int> avoidPass(Board::MAX_ARR_SIZE,0);
  avoidPass[Board::PASS_LOC] = 1;
  for(const vector<int>& blackAvoid: {vector<int>(),avoidPass}) {
    Search search(params,nnEval.get(),&logger,"friendly-pass-ownership-setup");
    search.setPosition(pla,board,hist);
    search.setAvoidMoveUntilByLoc(blackAvoid,avoid);
    search.runWholeSearch(pla);
    const int64_t searchesBefore = search.numSearchesBegun;
    testAssert(!search.avoidMoveUntilByLocWhite.empty());
    bool stopped = false;
    std::function<bool()> stopAfterSetup = [&]() noexcept {
      stopped = stopped || search.avoidMoveUntilByLocWhite.empty();
      return stopped;
    };
    Loc result = PlayUtils::maybeFriendlyPass(
      enabled_t::False,enabled_t::True,pla,originalMove,&search,auxiliaryVisits,&stopAfterSetup
    );
    testAssert(stopped && result == originalMove);
    testAssert(search.numSearchesBegun == searchesBefore);
    testAssert(search.searchParams == params && !search.alwaysIncludeOwnerMap);
  }
}

static void runCleanupBeforePassRestrictionTests(const string& modelFile) {
  Logger logger(nullptr,false,false,false);
  std::unique_ptr<NNEvaluator> nnEval(startNNEval(modelFile,logger,"cleanup-restriction",9,9,0,true,false,false,true,false));
  SearchParams params = SearchParams::forTestsV1();
  params.numThreads = 1;
  params.maxVisits = 8;
  params.maxPlayouts = 8;

  //Black's pass-alive area holds dead white stones, so passing first needs cleanup.
  const Board board = Board::parseBoard(9,9,R"%%(
ox.x.xx..
.x.x.x.xx
xxxx.xxx.
.x..x..xx
xxxxxxxxo
xoooxoooo
xo..o.ox.
oooo.o.oo
...ooooo.
)%%");
  const Player pla = P_BLACK;
  const BoardHistory hist(board,pla,Rules::parseRules("Chinese"),0,Search::resolveHistoryModes(params,nnEval.get()));
  AsyncBot bot(params,nnEval.get(),&logger,"cleanup-restriction");
  auto cleanup = [&](const vector<int>& blackAvoid, const vector<int>& whiteAvoid) {
    bot.setPosition(pla,board,hist);
    bot.setAvoidMoveUntilByLoc(blackAvoid,whiteAvoid);
    //The root safe area is computed when a search begins.
    bot.getSearchStopAndWait()->runWholeSearch(pla);
    return PlayUtils::maybeCleanupBeforePass(enabled_t::True,enabled_t::False,pla,Board::PASS_LOC,&bot);
  };

  const Loc unrestricted = cleanup({},{});
  testAssert(unrestricted != Board::PASS_LOC);
  //The opponent's restriction does not apply to the player to move.
  vector<int> avoid(Board::MAX_ARR_SIZE,0);
  avoid[unrestricted] = 1;
  testAssert(cleanup({},avoid) == unrestricted);

  //Exclude each cleanup move as it is proposed. The next one must differ, and once all are
  //excluded the search's pass is kept.
  std::fill(avoid.begin(),avoid.end(),0);
  int numExcluded = 0;
  while(true) {
    const Loc result = cleanup(avoid,{});
    if(result == Board::PASS_LOC)
      break;
    testAssert(avoid[result] == 0);
    testAssert(hist.isLegal(board,result,pla));
    avoid[result] = 1;
    numExcluded++;
    testAssert(numExcluded < board.x_size * board.y_size);
  }
  testAssert(numExcluded >= 1);
}

//A change of player clears the root history. The handicap, bonus points and button state belong to the game.
static void runPlayerSwitchScoringTests(const string& modelFile) {
  Logger logger(nullptr,false,false,false);
  std::unique_ptr<NNEvaluator> nnEval(startNNEval(modelFile,logger,"player-switch-scoring",9,9,0,true,false,false,true,false));
  const SearchParams params = SearchParams::forTestsV1();
  const BoardHistoryModes modes = Search::resolveHistoryModes(params,nnEval.get());
  auto loc = [](const char* s) { return Location::ofString(s,9,9); };
  //Chinese rules give white one point per handicap stone.
  const Rules chinese = Rules::parseRules("Chinese");
  testAssert(chinese.whiteHandicapBonusRule == Rules::WHB_N);

  {
    //Four handicap stones played as black moves, then the game goes on.
    Board board(9,9);
    BoardHistory hist(board,P_BLACK,chinese,0,modes);
    hist.setAssumeMultipleStartingBlackMovesAreHandicap(true);
    for(const char* s : {"C3","G7","C7","G3"})
      hist.makeBoardMoveAssumeLegal(board,loc(s),P_BLACK,NULL);
    hist.makeBoardMoveAssumeLegal(board,loc("E5"),P_WHITE,NULL);
    hist.makeBoardMoveAssumeLegal(board,loc("E3"),P_BLACK,NULL);
    testAssert(hist.presumedNextMovePla == P_WHITE);
    testAssert(hist.whiteHandicapBonusScore == 4.0f);

    //A search for black on white's turn, as kata-analyze B does. The cleared history has white stones on its
    //board, so it cannot count the handicap from there. The search rebuilds the root graph hash by replaying the
    //history from its initial state, which must therefore carry the count.
    SearchParams searchParams = params;
    searchParams.maxVisits = 20;
    Search search(searchParams,nnEval.get(),&logger,"player-switch-handicap");
    search.setPosition(P_WHITE,board,hist);
    search.runWholeSearch(P_BLACK);
    testAssert(search.getRootHist().moveHistory.size() == 0);
    testAssert(search.getRootHist().whiteHandicapBonusScore == 4.0f);
    testAssert(search.getRootHist().copyToInitial().whiteHandicapBonusScore == 4.0f);
    //The turn number, which the move temperature and the time allocation go by, stays that of the game.
    testAssert(search.getRootHist().getCurrentTurnNumber() == 6);
    //White's next move is out of turn for the search, so it clears the history again.
    testAssert(search.makeMove(loc("D5"),P_WHITE));
    testAssert(search.getRootHist().whiteHandicapBonusScore == 4.0f);
    testAssert(search.getRootHist().computeNumHandicapStones() == 4);
    testAssert(search.getRootHist().getCurrentTurnNumber() == 7);
    search.runWholeSearch(P_WHITE);
    testAssert(search.getRootHist().whiteHandicapBonusScore == 4.0f);
  }

  {
    //GTP places free handicap as black moves in a row. Each one after the first is out of turn.
    Board board(9,9);
    BoardHistory hist(board,P_BLACK,chinese,0,modes);
    hist.setAssumeMultipleStartingBlackMovesAreHandicap(true);
    Search search(params,nnEval.get(),&logger,"player-switch-free-placement");
    search.setPosition(P_BLACK,board,hist);
    testAssert(search.makeMove(loc("C3"),P_BLACK));
    testAssert(search.makeMove(loc("G7"),P_BLACK));
    testAssert(search.getRootHist().whiteHandicapBonusScore == 2.0f);
    //A search for black between placements does not fix the count.
    search.setPlayerAndClearHistory(P_BLACK);
    testAssert(search.makeMove(loc("C7"),P_BLACK));
    testAssert(search.getRootHist().whiteHandicapBonusScore == 3.0f);
    testAssert(search.makeMove(loc("E5"),P_WHITE));
    testAssert(search.getRootHist().whiteHandicapBonusScore == 3.0f);
    //Two white moves in a row set up a position, which is not a handicap game, and no less so if a search for
    //white comes between the two.
    search.setPlayerAndClearHistory(P_WHITE);
    testAssert(search.getRootHist().whiteHandicapBonusScore == 3.0f);
    testAssert(search.makeMove(loc("E3"),P_WHITE));
    testAssert(search.getRootHist().whiteHandicapBonusScore == 0.0f);
    testAssert(search.getRootHist().computeNumHandicapStones() == 0);
    testAssert(search.makeMove(loc("E7"),P_BLACK));
    testAssert(search.getRootHist().whiteHandicapBonusScore == 0.0f);
  }

  {
    //Handicap stones on the starting board stay a handicap when white moves twice in a row, with or without a
    //search for white between the two, so replaying the moves, as GTP does to undo one, counts the same.
    Board startBoard(9,9);
    for(const char* s : {"C3","G7","C7","G3"})
      testAssert(startBoard.setStone(loc(s),P_BLACK));
    BoardHistory startHist(startBoard,P_WHITE,chinese,0,modes);
    startHist.setAssumeMultipleStartingBlackMovesAreHandicap(true);
    testAssert(startHist.whiteHandicapBonusScore == 4.0f);
    Search search(params,nnEval.get(),&logger,"player-switch-start-board");
    for(int withSearchForWhite = 0; withSearchForWhite <= 1; withSearchForWhite++) {
      search.setPosition(P_WHITE,startBoard,startHist);
      testAssert(search.makeMove(loc("E5"),P_WHITE));
      if(withSearchForWhite)
        search.setPlayerAndClearHistory(P_WHITE);
      testAssert(search.makeMove(loc("E3"),P_WHITE));
      testAssert(search.getRootHist().whiteHandicapBonusScore == 4.0f);
      testAssert(search.getRootHist().computeNumHandicapStones() == 4);
    }
  }

  {
    //Without assumeMultipleStartingBlackMovesAreHandicap, black moves in a row are not a handicap, and clearing
    //the history between them does not make them one.
    Board board(9,9);
    BoardHistory hist(board,P_BLACK,chinese,0,modes);
    Search search(params,nnEval.get(),&logger,"player-switch-no-assume");
    search.setPosition(P_BLACK,board,hist);
    for(const char* s : {"C3","G7","C7"})
      testAssert(search.makeMove(loc(s),P_BLACK));
    search.setPlayerAndClearHistory(P_BLACK);
    testAssert(search.getRootHist().computeNumHandicapStones() == 0);
    testAssert(search.makeMove(loc("G3"),P_BLACK));
    testAssert(search.makeMove(loc("E5"),P_WHITE));
    testAssert(search.getRootHist().computeNumHandicapStones() == 0);
    testAssert(search.getRootHist().whiteHandicapBonusScore == 0.0f);
  }

  {
    //A handicap given explicitly, as an SGF's HA property does, survives a move out of turn.
    Board board(9,9);
    BoardHistory hist(board,P_BLACK,chinese,0,modes);
    hist.setOverrideNumHandicapStones(2);
    hist.makeBoardMoveAssumeLegal(board,loc("E5"),P_BLACK,NULL);
    hist.makeBoardMoveAssumeLegal(board,loc("C3"),P_WHITE,NULL);
    testAssert(hist.whiteHandicapBonusScore == 2.0f);
    Search search(params,nnEval.get(),&logger,"player-switch-override");
    search.setPosition(P_BLACK,board,hist);
    testAssert(search.makeMove(loc("G7"),P_WHITE));
    testAssert(search.getRootHist().whiteHandicapBonusScore == 2.0f);
  }

  {
    //Territory scoring takes a point per move made, except for moves in the second encore phase, and scores a
    //stone only if it was there when that phase began. A cleared history takes the stones now on the board as
    //the ones that were there, and counts the points to match, so the game is scored the same as without the clear.
    const Rules japanese = Rules::parseRules("Japanese");
    testAssert(japanese.scoringRule == Rules::SCORING_TERRITORY);
    Board board(9,9);
    BoardHistory hist(board,P_BLACK,japanese,0,modes);
    hist.makeBoardMoveAssumeLegal(board,loc("E5"),P_BLACK,NULL);
    hist.makeBoardMoveAssumeLegal(board,loc("C3"),P_WHITE,NULL);
    for(int i = 0; i<2; i++) {
      hist.makeBoardMoveAssumeLegal(board,Board::PASS_LOC,P_BLACK,NULL);
      hist.makeBoardMoveAssumeLegal(board,Board::PASS_LOC,P_WHITE,NULL);
    }
    testAssert(hist.encorePhase == 2);
    hist.makeBoardMoveAssumeLegal(board,loc("G7"),P_BLACK,NULL);
    testAssert(hist.whiteBonusScore == 0.0f);

    Board boardWithoutClear = board;
    BoardHistory histWithoutClear = hist;
    histWithoutClear.makeBoardMoveAssumeLegal(boardWithoutClear,Board::PASS_LOC,P_WHITE,NULL);
    histWithoutClear.makeBoardMoveAssumeLegal(boardWithoutClear,Board::PASS_LOC,P_BLACK,NULL);
    testAssert(histWithoutClear.isGameFinished && histWithoutClear.isScored);

    Search search(params,nnEval.get(),&logger,"player-switch-territory");
    search.setPosition(P_WHITE,board,hist);
    search.setPlayerAndClearHistory(P_BLACK);
    testAssert(search.getRootHist().encorePhase == 2);
    testAssert(search.getRootHist().whiteBonusScore == 1.0f);
    testAssert(search.makeMove(Board::PASS_LOC,P_BLACK));
    testAssert(search.makeMove(Board::PASS_LOC,P_WHITE));
    testAssert(search.getRootHist().isGameFinished && search.getRootHist().isScored);
    testAssert(search.getRootHist().finalWhiteMinusBlackScore == histWithoutClear.finalWhiteMinusBlackScore);
  }

  {
    //Under button rules, the first pass takes the button for half a point.
    const Rules agaButton = Rules::parseRules("AGA-Button");
    testAssert(agaButton.hasButton);
    Board board(9,9);
    BoardHistory hist(board,P_BLACK,agaButton,0,modes);
    hist.makeBoardMoveAssumeLegal(board,loc("E5"),P_BLACK,NULL);
    hist.makeBoardMoveAssumeLegal(board,loc("C3"),P_WHITE,NULL);
    hist.makeBoardMoveAssumeLegal(board,Board::PASS_LOC,P_BLACK,NULL);
    testAssert(!hist.hasButton);
    testAssert(hist.whiteBonusScore == -0.5f);

    //A search rebuilds the root graph hash by replaying the history from its initial state, which must therefore
    //carry the bonus and the taken button.
    SearchParams searchParams = params;
    searchParams.maxVisits = 20;
    Search search(searchParams,nnEval.get(),&logger,"player-switch-button");
    search.setPosition(P_WHITE,board,hist);
    search.runWholeSearch(P_BLACK);
    testAssert(!search.getRootHist().hasButton);
    testAssert(search.getRootHist().whiteBonusScore == -0.5f);
    testAssert(!search.getRootHist().copyToInitial().hasButton);
    testAssert(search.getRootHist().copyToInitial().whiteBonusScore == -0.5f);
    testAssert(search.makeMove(loc("G7"),P_WHITE));
    testAssert(!search.getRootHist().hasButton);
    testAssert(search.getRootHist().whiteBonusScore == -0.5f);
    search.runWholeSearch(P_BLACK);
    testAssert(search.getRootHist().whiteBonusScore == -0.5f);
  }
}

void Tests::runNNLessSearchTests() {
  cout << "Running neuralnetless search tests" << endl;
  NeuralNet::globalInitialize();

  //Placeholder, doesn't actually do anything since we have debugSkipNeuralNet = true
  string modelFile = "/dev/null";

  const bool logToStdout = false;
  const bool logToStderr = false;
  const bool logTime = false;
  Logger logger(nullptr, logToStdout, logToStderr, logTime);
  logger.addOStream(cout);
  //The fork's tests below log to their own silent logger: they check results with asserts, and anything they
  //logged here would go to stdout and so into tests/results/runOutputTests.txt.
  runRootReuseTimeCreditTests(modelFile);
  runRootReuseInvariantTests(modelFile);
  runRootReuseFutilePruningTests(modelFile);
  runRootReuseEvalCacheTests(modelFile);
  runDeepRestrictionEvalCacheTests(modelFile);
  runEvalCachePDAContextTests(modelFile);
  runFriendlyPassInterruptionTests(modelFile);
  runCleanupBeforePassRestrictionTests(modelFile);
  runPlayerSwitchScoringTests(modelFile);

  {
    cout << "===================================================================" << endl;
    cout << "Basic search with debugSkipNeuralNet and chosen move randomization" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 100;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(9,9,R"%%(
.........
.........
..x..o...
.........
..x...o..
...o.....
..o.x.x..
.........
.........
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);

    PrintTreeOptions options;
    options = options.maxDepth(1);
    search->printTree(cout, search->rootNode, options, P_WHITE);

    auto sampleChosenMoves = [&]() {
      std::map<Loc,int> moveLocsAndCounts;
      for(int i = 0; i<10000; i++) {
        Loc loc = search->getChosenMoveLoc();
        moveLocsAndCounts[loc] += 1;
      }
      vector<pair<Loc,int>> moveLocsAndCountsSorted;
      std::copy(moveLocsAndCounts.begin(),moveLocsAndCounts.end(),std::back_inserter(moveLocsAndCountsSorted));
      std::sort(moveLocsAndCountsSorted.begin(), moveLocsAndCountsSorted.end(), [](const pair<Loc,int>& a, const pair<Loc,int>& b) { return a.second > b.second; });

      for(int i = 0; i<moveLocsAndCountsSorted.size(); i++) {
        cout << Location::toString(moveLocsAndCountsSorted[i].first,board) << " " << moveLocsAndCountsSorted[i].second << endl;
      }
    };

    cout << "Chosen moves at temperature 0" << endl;
    sampleChosenMoves();

    {
      cout << "Chosen moves at temperature 1 but early temperature 0, when it's perfectly early" << endl;
      search->searchParams.chosenMoveTemperature = 1.0;
      search->searchParams.chosenMoveTemperatureEarly = 0.0;
      sampleChosenMoves();
    }

    {
      cout << "Chosen moves at temperature 1" << endl;
      search->searchParams.chosenMoveTemperature = 1.0;
      search->searchParams.chosenMoveTemperatureEarly = 1.0;
      sampleChosenMoves();
    }

    {
      cout << "Chosen moves at some intermediate temperature" << endl;
      //Ugly hack to artifically fill history. Breaks all sorts of invariants, but should work to
      //make the search htink there's some history to choose an intermediate temperature
      for(int i = 0; i<16; i++)
        search->rootHistory.moveHistory.emplace_back(Board::NULL_LOC,P_BLACK);

      search->searchParams.chosenMoveTemperature = 1.0;
      search->searchParams.chosenMoveTemperatureEarly = 0.0;
      search->searchParams.chosenMoveTemperatureHalflife = 16.0 * 19.0/9.0;
      sampleChosenMoves();
    }

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Testing preservation of search tree across moves" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 100;
    params.cpuctExploration *= 2;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(7,7,R"%%(
..xx...
xxxxxxx
.xx..xx
.xxoooo
xxxo...
ooooooo
...o...
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    {
      //--------------------------------------
      cout << "First perform a basic search." << endl;

      search->setPosition(nextPla,board,hist);
      search->runWholeSearch(nextPla);

      ConstSearchNodeChildrenReference children = search->rootNode->getChildren();
      int childrenCapacity = children.getCapacity();
      testAssert(childrenCapacity > 1);

      //In theory nothing requires this, but it would be kind of crazy if this were false
      testAssert(children.iterateAndCountChildren() > 1);
      testAssert(children[1].getIfAllocated() != NULL);

      Loc locToDescend = children[1].getMoveLoc();

      PrintTreeOptions options;
      options = options.maxDepth(1);
      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);
      search->printTree(cout, search->rootNode, options.onlyBranch(board,Location::toString(locToDescend,board)), P_WHITE);

      cout << endl;

      //--------------------------------------
      cout << "Next, make a move, and with no search, print the tree." << endl;

      search->makeMove(locToDescend,nextPla);
      nextPla = getOpp(nextPla);

      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);
      cout << endl;

      //--------------------------------------
      cout << "Then continue the search to complete 100 visits." << endl;

      search->runWholeSearch(nextPla);
      search->printTree(cout, search->rootNode, options, P_WHITE);
      cout << endl;
    }

    delete search;
    delete nnEval;

    cout << endl;
  }


  {
    cout << "===================================================================" << endl;
    cout << "Testing pruning of search tree across moves due to root restrictions" << endl;
    cout << "===================================================================" << endl;

    Board board = Board::parseBoard(7,7,R"%%(
..xx...
xx.xxxx
x.xx.xx
.xxoooo
xxxo..x
ooooooo
o..oo.x
)%%");
    Player nextPla = P_BLACK;
    Rules rules = Rules::getTrompTaylorish();
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("B5",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("pass",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("C6",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("pass",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("G7",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("pass",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("F3",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("pass",board),nextPla,NULL);
    nextPla = getOpp(nextPla);

    auto hasSuicideRootMoves = [](const Search* search) {
      ConstSearchNodeChildrenReference children = search->rootNode->getChildren();
      int childrenCapacity = children.getCapacity();
      for(int i = 0; i<childrenCapacity; i++) {
        const SearchNode* child = children[i].getIfAllocated();
        if(child == NULL)
          break;
        if(search->rootBoard.isSuicide(children[i].getMoveLoc(),search->rootPla))
          return true;
      }
      return false;
    };
    auto hasPassAliveRootMoves = [](const Search* search) {
      ConstSearchNodeChildrenReference children = search->rootNode->getChildren();
      int childrenCapacity = children.getCapacity();
      for(int i = 0; i<childrenCapacity; i++) {
        const SearchNode* child = children[i].getIfAllocated();
        if(child == NULL)
          break;
        if(search->rootSafeArea[children[i].getMoveLoc()] != C_EMPTY)
          return true;
      }
      return false;
    };


    {
      cout << "First with no pruning" << endl;
      NNEvaluator* nnEval = startNNEval(modelFile,logger,"seed1",NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,0,true,false,false,true,false);
      SearchParams params;
      params.maxVisits = 400;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed3");
      TestSearchOptions opts;

      search->setPosition(nextPla,board,hist);
      search->runWholeSearch(nextPla);
      PrintTreeOptions options;
      options = options.maxDepth(1);
      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);

      testAssert(hasSuicideRootMoves(search));

      delete search;
      delete nnEval;

      cout << endl;
    }

    {
      cout << "Next, with rootPruneUselessMoves" << endl;
      NNEvaluator* nnEval = startNNEval(modelFile,logger,"seed1",NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,0,true,false,false,true,false);
      SearchParams params;
      params.maxVisits = 400;
      params.rootPruneUselessMoves = true;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed3");
      TestSearchOptions opts;

      search->setPosition(nextPla,board,hist);
      search->runWholeSearch(nextPla);
      PrintTreeOptions options;
      options = options.maxDepth(1);
      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);

      testAssert(!hasSuicideRootMoves(search));

      delete search;
      delete nnEval;

      cout << endl;
    }

    cout << "Progress the game, having black fill space while white passes..." << endl;
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("A7",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("pass",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("E7",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("pass",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("F7",board),nextPla,NULL);
    nextPla = getOpp(nextPla);

    {
      cout << "Searching on the opponent, the move before" << endl;
      NNEvaluator* nnEval = startNNEval(modelFile,logger,"seed1b",NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,0,true,false,false,true,false);
      SearchParams params;
      params.maxVisits = 400;
      params.rootPruneUselessMoves = true;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed3");
      TestSearchOptions opts;

      search->setPosition(nextPla,board,hist);
      search->runWholeSearch(nextPla);
      PrintTreeOptions options;
      options = options.maxDepth(1);
      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);
      search->printTree(cout, search->rootNode, options.onlyBranch(board,"pass"), P_WHITE);

      cout << endl;

      cout << "Now play forward the pass. The tree should still have useless suicides and also other moves in it" << endl;
      search->makeMove(Board::PASS_LOC,nextPla);
      testAssert(hasSuicideRootMoves(search));
      testAssert(hasPassAliveRootMoves(search));

      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);

      cout << endl;

      cout << "But the moment we begin a search, it should no longer." << endl;
      search->beginSearch(false);
      testAssert(!hasSuicideRootMoves(search));
      testAssert(!hasPassAliveRootMoves(search));

      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);

      cout << endl;

      cout << "Continue searching a bit more" << endl;
      search->runWholeSearch(getOpp(nextPla));

      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);

      delete search;
      delete nnEval;
      cout << endl;
    }

  }

  {
    cout << "===================================================================" << endl;
    cout << "Testing search tree update near terminal positions" << endl;
    cout << "===================================================================" << endl;

    Board board = Board::parseBoard(7,7,R"%%(
x.xx.xx
xxx.xxx
xxxxxxx
xxxxxxx
ooooooo
ooooooo
o..o.oo
)%%");

    Player nextPla = P_WHITE;
    Rules rules = Rules::getTrompTaylorish();
    rules.multiStoneSuicideLegal = false;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    {
      cout << "First with no pruning" << endl;
      NNEvaluator* nnEval = startNNEval(modelFile,logger,"seed1",NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,0,true,false,false,true,false);
      SearchParams params;
      params.maxVisits = 400;
      params.dynamicScoreUtilityFactor = 0.5;
      params.useLcbForSelection = true;

      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed3");
      TestSearchOptions opts;

      search->setPosition(nextPla,board,hist);
      search->runWholeSearch(nextPla);
      PrintTreeOptions options;
      options = options.maxDepth(1);
      options = options.printSqs(true);
      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);

      cout << "Begin search is idempotent?" << endl;
      search->beginSearch(false);
      search->printTree(cout, search->rootNode, options, P_WHITE);
      search->makeMove(Location::ofString("B1",board),nextPla);
      search->printTree(cout, search->rootNode, options, P_WHITE);
      search->beginSearch(false);
      search->printTree(cout, search->rootNode, options, P_WHITE);

      delete search;
      delete nnEval;

      cout << endl;
    }
  }

  {
    cout << "===================================================================" << endl;
    cout << "Testing pruning of search tree at root node due to symmetries: empty board" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 5000;
    params.cpuctExploration *= 4;
    params.rootSymmetryPruning = true;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(9,9,R"%%(
.........
.........
.........
.........
.........
.........
.........
.........
.........
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);

    cout << search->rootBoard << endl;

    PrintTreeOptions options;
    options = options.maxDepth(1);
    search->printTree(cout, search->rootNode, options, P_WHITE);
    //Print the subtree under a move
    cout << "H8 subtree: " << endl;
    Loc locToDescend = Location::ofString("H8",search->rootBoard);
    search->printTree(cout, search->rootNode, options.onlyBranch(search->rootBoard,Location::toString(locToDescend,search->rootBoard)), P_WHITE);

    //Enumerate the tree and make sure every node is indeed hit exactly once in postorder.
    TestSearchCommon::verifyTreePostOrder(search,-1);

    //--------------------------------------
    cout << "Next, make a move, and with no search, print the tree." << endl;

    search->makeMove(locToDescend,nextPla);
    nextPla = getOpp(nextPla);

    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    cout << endl;

    //Enumerate the tree and make sure every node is indeed hit exactly once in postorder.
    TestSearchCommon::verifyTreePostOrder(search,-1);

    //--------------------------------------
    cout << "Begin search but make no additional playouts, print the tree." << endl;
    const bool pondering = false;
    search->beginSearch(pondering);
    search->printTree(cout, search->rootNode, options, P_WHITE);
    cout << endl;

    //Enumerate the tree and make sure every node is indeed hit exactly once in postorder.
    TestSearchCommon::verifyTreePostOrder(search,-1);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Testing pruning of search tree at root node due to symmetries: asymmetry board" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 2000;
    params.rootSymmetryPruning = true;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(9,9,R"%%(
.........
.........
.........
.........
.......O.
.........
.........
...X.....
.........
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);

    cout << search->rootBoard << endl;

    PrintTreeOptions options;
    options = options.maxDepth(1);
    search->printTree(cout, search->rootNode, options, P_WHITE);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Testing pruning of search tree at root node due to symmetries, allowing only diagonal flips: empty board" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 5000;
    params.rootSymmetryPruning = true;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(9,9,R"%%(
.........
.........
.........
.........
.........
.........
.........
.........
.........
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    search->setPosition(nextPla,board,hist);
    search->setRootSymmetryPruningOnly({0,3,4,7});
    search->runWholeSearch(nextPla);

    cout << search->rootBoard << endl;

    PrintTreeOptions options;
    options = options.maxDepth(1);
    search->printTree(cout, search->rootNode, options, P_WHITE);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Testing pruning of search tree at root node due to symmetries, allowing only diagonal flips: only one diagonal possible" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 5000;
    params.rootSymmetryPruning = true;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(9,9,R"%%(
.........
.........
.........
.........
....o....
.........
..x......
.........
.........
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    search->setPosition(nextPla,board,hist);
    search->setRootSymmetryPruningOnly({0,3,4,7});
    search->runWholeSearch(nextPla);

    cout << search->rootBoard << endl;

    PrintTreeOptions options;
    options = options.maxDepth(1);
    search->printTree(cout, search->rootNode, options, P_WHITE);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Testing pruning of search tree at root node due to symmetries, allowing only diagonal flips: empty board, with avoid moves" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 5000;
    params.rootSymmetryPruning = true;
    params.wideRootNoise = 0.05;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(9,9,R"%%(
.......xx
xx.....xx
.........
....x....
.........
.........
.....x...
xx......x
.......xx
)%%");

    vector<int> avoidMoveUntilByLoc(Board::MAX_ARR_SIZE);
    for(int y = 0; y < board.y_size; y++) {
      for(int x = 0; x < board.x_size; x++) {
        Loc loc = Location::getLoc(x,y,board.x_size);
        if(board.colors[loc] == C_BLACK) {
          avoidMoveUntilByLoc[loc] = 0;
          board.setStone(loc,C_EMPTY);
        }
        else
          avoidMoveUntilByLoc[loc] = (y % 2 == 0 ? 1 : 2);
      }
    }

    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    search->setPosition(nextPla,board,hist);
    search->setRootSymmetryPruningOnly({0,3,4,7});
    search->setAvoidMoveUntilByLoc(avoidMoveUntilByLoc,avoidMoveUntilByLoc);
    search->runWholeSearch(nextPla);

    cout << search->rootBoard << endl;

    PrintTreeOptions options;
    options = options.maxDepth(1);
    search->printTree(cout, search->rootNode, options, P_WHITE);

    nlohmann::json json;
    Player perspective = P_WHITE;
    int analysisPVLen = 2;
    bool preventEncore = true;
    bool includePolicy = false;
    bool includeOwnership = false;
    bool includeOwnershipStdev = false;
    bool includeMovesOwnership = false;
    bool includeMovesOwnershipStdev = false;
    bool includePVVisits = false;
    bool includeNoResultValue = false;
    bool suc = search->getAnalysisJson(
      perspective, analysisPVLen, preventEncore,
      includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
      includeNoResultValue,
      json
    );
    testAssert(suc);
    cout << json << endl;

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Testing pruning of search tree at root node due to symmetries, allowing only diagonal flips: only one diagonal possible, with avoid moves" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 5000;
    params.rootSymmetryPruning = true;
    params.wideRootNoise = 0.05;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(9,9,R"%%(
.......xx
xx.....xx
.........
....xo...
....o....
.........
.....x...
xx......x
.......xx
)%%");

    vector<int> avoidMoveUntilByLoc(Board::MAX_ARR_SIZE);
    for(int y = 0; y < board.y_size; y++) {
      for(int x = 0; x < board.x_size; x++) {
        Loc loc = Location::getLoc(x,y,board.x_size);
        if(board.colors[loc] == C_BLACK) {
          avoidMoveUntilByLoc[loc] = 0;
          board.setStone(loc,C_EMPTY);
        }
        else
          avoidMoveUntilByLoc[loc] = (y % 2 == 0 ? 1 : 2);
      }
    }

    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    search->setPosition(nextPla,board,hist);
    search->setRootSymmetryPruningOnly({0,3,4,7});
    search->setAvoidMoveUntilByLoc(avoidMoveUntilByLoc,avoidMoveUntilByLoc);
    search->runWholeSearch(nextPla);

    cout << search->rootBoard << endl;

    PrintTreeOptions options;
    options = options.maxDepth(1);
    search->printTree(cout, search->rootNode, options, P_WHITE);

    nlohmann::json json;
    Player perspective = P_WHITE;
    int analysisPVLen = 2;
    bool preventEncore = true;
    bool includePolicy = false;
    bool includeOwnership = false;
    bool includeOwnershipStdev = false;
    bool includeMovesOwnership = false;
    bool includeMovesOwnershipStdev = false;
    bool includePVVisits = false;
    bool includeNoResultValue = false;
    bool suc = search->getAnalysisJson(
      perspective, analysisPVLen, preventEncore,
      includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
      includeNoResultValue,
      json
    );
    testAssert(suc);
    cout << json << endl;

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Testing pruning of search tree at root node, no symmetries, with avoid moves" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 5000;
    params.rootSymmetryPruning = false;
    params.wideRootNoise = 0.05;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(9,9,R"%%(
.......xx
xx.....xx
.........
....xo...
....o....
.........
.....x...
xx......x
.......xx
)%%");

    vector<int> avoidMoveUntilByLoc(Board::MAX_ARR_SIZE);
    for(int y = 0; y < board.y_size; y++) {
      for(int x = 0; x < board.x_size; x++) {
        Loc loc = Location::getLoc(x,y,board.x_size);
        if(board.colors[loc] == C_BLACK) {
          avoidMoveUntilByLoc[loc] = 0;
          board.setStone(loc,C_EMPTY);
        }
        else
          avoidMoveUntilByLoc[loc] = (y % 2 == 0 ? 1 : 2);
      }
    }

    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    search->setPosition(nextPla,board,hist);
    search->setRootSymmetryPruningOnly({0,3,4,7});
    search->setAvoidMoveUntilByLoc(avoidMoveUntilByLoc,avoidMoveUntilByLoc);
    search->runWholeSearch(nextPla);

    cout << search->rootBoard << endl;

    PrintTreeOptions options;
    options = options.maxDepth(1);
    search->printTree(cout, search->rootNode, options, P_WHITE);

    nlohmann::json json;
    Player perspective = P_WHITE;
    int analysisPVLen = 2;
    bool preventEncore = true;
    bool includePolicy = false;
    bool includeOwnership = false;
    bool includeOwnershipStdev = false;
    bool includeMovesOwnership = false;
    bool includeMovesOwnershipStdev = false;
    bool includePVVisits = false;
    bool includeNoResultValue = false;
    bool suc = search->getAnalysisJson(
      perspective, analysisPVLen, preventEncore,
      includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
      includeNoResultValue,
      json
    );
    testAssert(suc);
    cout << json << endl;

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Non-square board search" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",7,17,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 100;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(7,17,R"%%(
.......
.......
..x.o..
.......
...o...
.......
.......
.......
.......
.......
...x...
.......
.......
..xx...
..oox..
....o..
.......
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);

    cout << search->rootBoard << endl;

    PrintTreeOptions options;
    options = options.maxDepth(1);
    search->printTree(cout, search->rootNode, options, P_WHITE);

    delete search;
    delete nnEval;
    cout << endl;
  }


  {
    cout << "===================================================================" << endl;
    cout << "Visualize dirichlet noise" << endl;
    cout << "===================================================================" << endl;

    SearchParams params;
    params.rootNoiseEnabled = true;
    Rand rand("noiseVisualize");

    auto run = [&](int xSize, int ySize) {
      Board board(xSize,ySize);
      int nnXLen = 19;
      int nnYLen = 19;
      float sum = 0.0;
      int counter = 0;

      float origPolicyProbs[NNPos::MAX_NN_POLICY_SIZE];
      float policyProbs[NNPos::MAX_NN_POLICY_SIZE];
      std::fill(policyProbs,policyProbs+NNPos::MAX_NN_POLICY_SIZE,-1.0f);
      {
        for(int y = 0; y<board.y_size; y++) {
          for(int x = 0; x<board.x_size; x++) {
            int pos = NNPos::xyToPos(x,y,nnXLen);
            policyProbs[pos] = (float)pow(0.9,counter++);
            sum += policyProbs[pos];
          }
        }
        int pos = NNPos::locToPos(Board::PASS_LOC,board.x_size,nnXLen,nnYLen);
        policyProbs[pos] = (float)pow(0.9,counter++);
        sum += policyProbs[pos];

        for(int i = 0; i<NNPos::MAX_NN_POLICY_SIZE; i++) {
          if(policyProbs[i] >= 0.0)
            policyProbs[i] /= sum;
        }
      }

      std::copy(policyProbs,policyProbs+NNPos::MAX_NN_POLICY_SIZE,origPolicyProbs);
      Search::addDirichletNoise(params, rand, NNPos::MAX_NN_POLICY_SIZE, policyProbs);

      {
        for(int y = 0; y<board.y_size; y++) {
          for(int x = 0; x<board.x_size; x++) {
            int pos = NNPos::xyToPos(x,y,nnXLen);
            cout << Global::strprintf("%+6.2f ", 100.0*(policyProbs[pos] - origPolicyProbs[pos]));
          }
          cout << endl;
        }
        int pos = NNPos::locToPos(Board::PASS_LOC,board.x_size,nnXLen,nnYLen);
        cout << Global::strprintf("%+6.2f ", 100.0*(policyProbs[pos] - origPolicyProbs[pos]));
        cout << endl;
      }
    };

    run(19,19);
    run(11,7);
  }

  {
    cout << "===================================================================" << endl;
    cout << "Search tolerates moving past game end" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",7,7,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 200;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Search* search2 = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Search* search3 = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;
    PrintTreeOptions options;
    options = options.maxDepth(1);

    Board board = Board::parseBoard(7,7,R"%%(
.x.xo.o
xxxoooo
xxxxoo.
x.xo.oo
xxxoooo
xxxxooo
.xxxooo
)%%");
    Player nextPla = P_WHITE;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    search->setPosition(nextPla,board,hist);
    search2->setPosition(nextPla,board,hist);
    search3->setPosition(nextPla,board,hist);

    search->makeMove(Location::ofString("C7",board),nextPla);
    search2->makeMove(Location::ofString("C7",board),nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("C7",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    search3->setPosition(nextPla,board,hist);

    search->makeMove(Location::ofString("pass",board),nextPla);
    search2->makeMove(Location::ofString("pass",board),nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("pass",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    search3->setPosition(nextPla,board,hist);
    board.checkConsistency();

    search2->runWholeSearch(nextPla);

    search->makeMove(Location::ofString("pass",board),nextPla);
    search2->makeMove(Location::ofString("pass",board),nextPla);
    board.checkConsistency();
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("pass",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    search3->setPosition(nextPla,board,hist);

    testAssert(hist.isGameFinished);

    search->runWholeSearch(nextPla);
    search2->runWholeSearch(nextPla);
    search3->runWholeSearch(nextPla);

    hist.printDebugInfo(cout,board);
    cout << "Search made move after gameover" << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    cout << "Search made move (carrying tree over) after gameover" << endl;
    search2->printTree(cout, search2->rootNode, options, P_WHITE);
    cout << "Position was set after gameover" << endl;
    search3->printTree(cout, search3->rootNode, options, P_WHITE);

    cout << "Recapturing ko after two passes and supposed game over (violates superko)" << endl;
    search->makeMove(Location::ofString("D7",board),nextPla);
    search2->makeMove(Location::ofString("D7",board),nextPla);
    hist.makeBoardMoveAssumeLegal(board,Location::ofString("D7",board),nextPla,NULL);
    nextPla = getOpp(nextPla);
    search3->setPosition(nextPla,board,hist);

    search->runWholeSearch(nextPla);
    search2->runWholeSearch(nextPla);
    search3->runWholeSearch(nextPla);

    hist.printDebugInfo(cout,board);
    cout << "Search made move" << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    cout << "Search made move (carrying tree over)" << endl;
    search2->printTree(cout, search2->rootNode, options, P_WHITE);
    cout << "Position was set" << endl;
    search3->printTree(cout, search3->rootNode, options, P_WHITE);

    delete search;
    delete search2;
    delete search3;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Integrity of value bias, mem safety and updates" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",7,7,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 500;
    params.subtreeValueBiasFactor = 0.5;
    params.chosenMoveTemperature = 0;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    Board board = Board::parseBoard(7,7,R"%%(
x.xxxx.
xxxooxx
xxxxox.
xxx.oxx
ooxoooo
o.oo.oo
.oooooo
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Searching again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Searching again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);


    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Value bias with ko" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"seeeed",14,14,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 2000;
    params.subtreeValueBiasFactor = 0.8;
    params.chosenMoveTemperature = 0;
    Search* search = new Search(params, nnEval, &logger, "seeeed");
    Rules rules = Rules::parseRules("japanese");
    Board board = Board::parseBoard(14,14,R"%%(
.oo.ox.xxxxxxx
o.oooxxxxxxxxx
xooxxxxxxxxxxx
.xxxxxxxxxxxxx
xxxxxxxooooxxx
xxxxxxxo.ox.x.
xxxxxxoooooxxx
xxxxxxo.oo.oxx
xxxxxxooooooxx
oxxxxxxxxxxxx.
.oooxxxxxxxxxx
oo.oxxxxxxxxoo
.ooooooooooo..
ooooo.oooooooo
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Searching again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Searching again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);


    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Analysis json" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 10;
    params.subtreeValueBiasFactor = 0.5;
    params.chosenMoveTemperature = 0;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    search->setAlwaysIncludeOwnerMap(true);
    Rules rules = Rules::getTrompTaylorish();
    Board board = Board::parseBoard(7,7,R"%%(
.......
.......
.......
.......
.......
.......
.......
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);
    search->printTree(cout, search->rootNode, options, P_WHITE);
    nlohmann::json json;
    Player perspective = P_WHITE;
    int analysisPVLen = 2;
    bool preventEncore = true;
    bool includePolicy = true;
    bool includeOwnership = true;
    bool includeOwnershipStdev = false;
    bool includeMovesOwnership = false;
    bool includeMovesOwnershipStdev = false;
    bool includePVVisits = true;
    bool includeNoResultValue = false;
    bool suc = search->getAnalysisJson(
      perspective, analysisPVLen, preventEncore,
      includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
      includeNoResultValue,
      json
    );
    testAssert(suc);
    cout << json << endl;

    delete search;
    delete nnEval;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Analysis json with moves ownership and stdev" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"movesown",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 4;
    params.subtreeValueBiasFactor = 0.5;
    params.chosenMoveTemperature = 0;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    search->setAlwaysIncludeOwnerMap(true);
    Rules rules = Rules::getTrompTaylorish();
    Board board = Board::parseBoard(7,7,R"%%(
.......
.......
.......
.......
.......
.......
.......
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);
    search->printTree(cout, search->rootNode, options, P_WHITE);
    nlohmann::json json;
    Player perspective = P_WHITE;
    int analysisPVLen = 2;
    bool preventEncore = true;
    bool includePolicy = false;
    bool includeOwnership = true;
    bool includeOwnershipStdev = true;
    bool includeMovesOwnership = true;
    bool includeMovesOwnershipStdev = true;
    bool includePVVisits = false;
    bool includeNoResultValue = false;
    bool suc = search->getAnalysisJson(
      perspective, analysisPVLen, preventEncore,
      includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
      includeNoResultValue,
      json
    );
    testAssert(suc);
    cout << json << endl;

    delete search;
    delete nnEval;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Analysis json with moves ownership and stdev and symmetry" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"movesown",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 4;
    params.subtreeValueBiasFactor = 0.5;
    params.chosenMoveTemperature = 0;
    params.rootSymmetryPruning = true;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    search->setAlwaysIncludeOwnerMap(true);
    Rules rules = Rules::getTrompTaylorish();
    Board board = Board::parseBoard(7,7,R"%%(
.......
.......
.......
.......
.......
.......
.......
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);
    search->printTree(cout, search->rootNode, options, P_WHITE);
    nlohmann::json json;
    Player perspective = P_WHITE;
    int analysisPVLen = 2;
    bool preventEncore = true;
    bool includePolicy = false;
    bool includeOwnership = true;
    bool includeOwnershipStdev = true;
    bool includeMovesOwnership = true;
    bool includeMovesOwnershipStdev = true;
    bool includePVVisits = false;
    bool includeNoResultValue = false;
    bool suc = search->getAnalysisJson(
      perspective, analysisPVLen, preventEncore,
      includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
      includeNoResultValue,
      json
    );
    testAssert(suc);
    cout << json << endl;

    delete search;
    delete nnEval;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Analysis json 2" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,9,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 10;
    params.subtreeValueBiasFactor = 0.5;
    params.chosenMoveTemperature = 0;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    search->setAlwaysIncludeOwnerMap(false);
    Rules rules = Rules::getTrompTaylorish();
    Board board = Board::parseBoard(9,6,R"%%(
.........
ooooooooo
oooxxxooo
..xxxxx..
xxx...xxx
xxxxxxxxx
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);
    search->printTree(cout, search->rootNode, options, P_WHITE);
    nlohmann::json json;
    Player perspective = P_WHITE;
    int analysisPVLen = 2;
    bool preventEncore = true;
    bool includePolicy = true;
    bool includeOwnership = false;
    bool includeOwnershipStdev = false;
    bool includeMovesOwnership = false;
    bool includeMovesOwnershipStdev = false;
    bool includePVVisits = false;
    bool includeNoResultValue = false;
    bool suc = search->getAnalysisJson(
      perspective, analysisPVLen, preventEncore,
      includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
      includeNoResultValue,
      json
    );
    testAssert(suc);
    cout << json << endl;

    delete search;
    delete nnEval;
  }


  {
    cout << "===================================================================" << endl;
    cout << "Search results at 0, 1, 2 visits, and at terminal position" << endl;
    cout << "===================================================================" << endl;

    auto printResults = [](const Search* search, bool allowDirectPolicyMoves) {
      ReportedSearchValues values;
      cout << "getRootVisits " << search->getRootVisits() << endl;
      bool suc = search->getRootValues(values);
      cout << "getRootValues success: " << suc << endl;
      if(suc)
        cout << values.visits << " " << values.weight << " " << values.winLossValue << endl;

      suc = search->getPrunedRootValues(values);
      cout << "getPrunedRootValues success: " << suc << endl;
      if(suc)
        cout << values.visits << " " << values.weight << " " << values.winLossValue << endl;

      const SearchNode* node = search->getRootNode();
      if(node != NULL && (node = search->getChildForMove(node, Board::PASS_LOC)) != NULL)
      {
        suc = search->getNodeValues(node, values);
        cout << "getNodeValues for pass child success: " << suc << endl;
        if(suc)
          cout << values.visits << " " << values.weight << " " << values.winLossValue << endl;

        suc = search->getPrunedNodeValues(node, values);
        cout << "getPrunedNodeValues for pass child success: " << suc << endl;
        if(suc)
          cout << values.visits << " " << values.weight << " " << values.winLossValue << endl;
      }

      vector<double> playSelectionValues;
      vector<Loc> locs; // not used
      if(allowDirectPolicyMoves)
        suc = search->getPlaySelectionValues(locs,playSelectionValues,NULL,1.0);
      else {
        if(search->rootNode == NULL)
          suc = false;
        else
          suc = search->getPlaySelectionValues(*(search->rootNode),locs,playSelectionValues,NULL,1.0,allowDirectPolicyMoves);
      }
      cout << "getPlaySelectionValues success: " << suc << endl;
      if(suc) {
        for(size_t i = 0; i<playSelectionValues.size(); i++) {
          cout << Location::toString(locs[i],search->getRootBoard()) << " " << playSelectionValues[i] << endl;
        }
      }
      nlohmann::json json;
      Player perspective = P_WHITE;
      int analysisPVLen = 2;
      bool preventEncore = true;
      bool includePolicy = true;
      bool includeOwnership = false;
      bool includeOwnershipStdev = false;
      bool includeMovesOwnership = false;
      bool includeMovesOwnershipStdev = false;
      bool includePVVisits = true;
      bool includeNoResultValue = false;
      suc = search->getAnalysisJson(
        perspective, analysisPVLen, preventEncore,
        includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
        includeNoResultValue,
        json
      );
      cout << "getAnalysisJson success: " << suc << endl;
      cout << json << endl;
    };

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,9,0,true,false,false,true,false);
    Rules rules = Rules::getTrompTaylorish();
    Board board = Board::parseBoard(7,7,R"%%(
.......
.......
..O....
....O..
..X.X..
.......
.......
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    {
      SearchParams params;
      params.maxVisits = 1;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
      search->setPosition(nextPla,board,hist);
      search->beginSearch(false);

      cout << "Testing 0 visits allowDirectPolicyMoves false..." << endl;
      bool allowDirectPolicyMoves = false;
      printResults(search,allowDirectPolicyMoves);
      delete search;
    }
    {
      SearchParams params;
      params.maxVisits = 1;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
      search->setPosition(nextPla,board,hist);
      search->beginSearch(false);

      cout << "Testing 0 visits allowDirectPolicyMoves true..." << endl;
      bool allowDirectPolicyMoves = true;
      printResults(search,allowDirectPolicyMoves);
      delete search;
    }
    {
      SearchParams params;
      params.maxVisits = 1;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
      search->setPosition(nextPla,board,hist);
      search->runWholeSearch(nextPla);

      cout << "Testing 1 visits allowDirectPolicyMoves false..." << endl;
      bool allowDirectPolicyMoves = false;
      printResults(search,allowDirectPolicyMoves);
      delete search;
    }
    {
      SearchParams params;
      params.maxVisits = 1;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
      search->setPosition(nextPla,board,hist);
      search->runWholeSearch(nextPla);

      cout << "Testing 1 visits allowDirectPolicyMoves true..." << endl;
      bool allowDirectPolicyMoves = true;
      printResults(search,allowDirectPolicyMoves);
      delete search;
    }
    {
      SearchParams params;
      params.maxVisits = 2;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
      search->setPosition(nextPla,board,hist);
      search->runWholeSearch(nextPla);

      cout << "Testing 2 visits allowDirectPolicyMoves false..." << endl;
      bool allowDirectPolicyMoves = false;
      printResults(search,allowDirectPolicyMoves);
      delete search;
    }
    {
      SearchParams params;
      params.maxVisits = 2;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
      search->setPosition(nextPla,board,hist);
      search->runWholeSearch(nextPla);

      cout << "Testing 2 visits allowDirectPolicyMoves true..." << endl;
      bool allowDirectPolicyMoves = true;
      printResults(search,allowDirectPolicyMoves);
      delete search;
    }
    {
      SearchParams params;
      params.maxVisits = 2;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
      search->setPosition(nextPla,board,hist);
      search->makeMove(Board::PASS_LOC,P_BLACK);
      search->makeMove(Board::PASS_LOC,P_WHITE);
      search->runWholeSearch(nextPla);

      cout << "Testing 2 visits terminal position allowDirectPolicyMoves false..." << endl;
      bool allowDirectPolicyMoves = false;
      printResults(search,allowDirectPolicyMoves);
      delete search;
    }
    {
      SearchParams params;
      params.maxVisits = 2;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
      search->setPosition(nextPla,board,hist);
      search->makeMove(Board::PASS_LOC,P_BLACK);
      search->makeMove(Board::PASS_LOC,P_WHITE);
      search->runWholeSearch(nextPla);

      cout << "Testing 2 visits terminal position allowDirectPolicyMoves true..." << endl;
      bool allowDirectPolicyMoves = true;
      printResults(search,allowDirectPolicyMoves);
      delete search;
    }
    {
      SearchParams params;
      params.maxVisits = 1000;
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
      search->setPosition(nextPla,board,hist);
      search->makeMove(Board::PASS_LOC,P_BLACK);
      search->setRootHintLoc(Board::PASS_LOC);
      search->runWholeSearch(P_WHITE);

      cout << "Testing 1000 visits just before terminal position allowDirectPolicyMoves false..." << endl;
      bool allowDirectPolicyMoves = false;
      printResults(search,allowDirectPolicyMoves);

      cout << "Testing 1000 visits just before terminal position, then playing the pass and having tree reuse. allowDirectPolicyMoves false..." << endl;
      search->makeMove(Board::PASS_LOC,P_WHITE);
      printResults(search,allowDirectPolicyMoves);

      delete search;
    }

    delete nnEval;
  }


  {
    cout << "===================================================================" << endl;
    cout << "Testing coherence of search tree recursive walking" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 1000;
    params.dynamicScoreUtilityFactor = 3.0;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(7,7,R"%%(
x.xx.x.
xx.x.xx
xxx..xx
...ooo.
xxxo.o.
ooooooo
.o.oo.x
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    {
      //--------------------------------------
      cout << "First perform a basic search." << endl;

      search->setPosition(nextPla,board,hist);
      search->runWholeSearch(nextPla);

      ConstSearchNodeChildrenReference children = search->rootNode->getChildren();
      int childrenCapacity = children.getCapacity();
      testAssert(childrenCapacity > 1);

      //In theory nothing requires this, but it would be kind of crazy if this were false
      testAssert(children.iterateAndCountChildren() > 1);
      testAssert(children[1].getIfAllocated() != NULL);

      Loc locToDescend = children[1].getMoveLoc();

      PrintTreeOptions options;
      options = options.maxDepth(1);
      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);
      search->printTree(cout, search->rootNode, options.onlyBranch(board,Location::toString(locToDescend,board)), P_WHITE);

      cout << endl;

      //Enumerate the tree and make sure every node is indeed hit exactly once in postorder.
      TestSearchCommon::verifyTreePostOrder(search,-1);

      //--------------------------------------
      cout << "Next, make a move, and with no search, print the tree." << endl;

      search->makeMove(locToDescend,nextPla);
      nextPla = getOpp(nextPla);

      cout << search->rootBoard << endl;
      search->printTree(cout, search->rootNode, options, P_WHITE);
      cout << endl;

      //Enumerate the tree and make sure every node is indeed hit exactly once in postorder.
      TestSearchCommon::verifyTreePostOrder(search,-1);

      //--------------------------------------
      cout << "Begin search but make no additional playouts, print the tree." << endl;
      const bool pondering = false;
      search->beginSearch(pondering);
      search->printTree(cout, search->rootNode, options, P_WHITE);
      cout << endl;

      //Enumerate the tree and make sure every node is indeed hit exactly once in postorder.
      TestSearchCommon::verifyTreePostOrder(search,-1);
    }

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Testing avoiding of all or almost all moves" << endl;
    cout << "===================================================================" << endl;

    SearchParams params;
    params.maxVisits = 100;
    Rules rules = Rules::getTrompTaylorish();
    TestSearchOptions opts;

    Board board = Board::parseBoard(9,5,R"%%(
xx..x..xx
xxxxxxxxx
....oxoxo
ooooooooo
oo..o..oo
)%%");

    {
      NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,5,0,true,false,false,true,false);
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed1234");
      cout << "Avoid all but 2 moves for both players, including passing" << endl;
      vector<int> avoidMoveUntilByLoc(Board::MAX_ARR_SIZE);
      for(int y = 0; y < board.y_size; y++) {
        for(int x = 0; x < board.x_size; x++) {
          Loc loc = Location::getLoc(x,y,board.x_size);
          if(x == 0 || x == 1) {
            avoidMoveUntilByLoc[loc] = 0;
          }
          else {
            avoidMoveUntilByLoc[loc] = 3;
          }
        }
      }
      avoidMoveUntilByLoc[Board::PASS_LOC] = 3;

      Player nextPla = P_WHITE;
      BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

      search->setPosition(nextPla,board,hist);
      search->setAvoidMoveUntilByLoc(avoidMoveUntilByLoc,avoidMoveUntilByLoc);
      search->runWholeSearch(nextPla);

      cout << search->rootBoard << endl;
      PrintTreeOptions options;
      options = options.maxDepth(4);
      search->printTree(cout, search->rootNode, options, P_WHITE);

      nlohmann::json json;
      Player perspective = P_WHITE;
      int analysisPVLen = 2;
      bool preventEncore = true;
      bool includePolicy = false;
      bool includeOwnership = false;
      bool includeOwnershipStdev = false;
      bool includeMovesOwnership = false;
      bool includeMovesOwnershipStdev = false;
      bool includePVVisits = false;
      bool includeNoResultValue = false;
      bool suc = search->getAnalysisJson(
        perspective, analysisPVLen, preventEncore,
        includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
        includeNoResultValue,
        json
      );
      testAssert(suc);
      cout << json << endl;

      //--------------------------------------
      cout << "Next, make a move, and with no search, print the tree." << endl;

      Loc locToDescend = Location::ofString("B3",search->rootBoard);
      search->makeMove(locToDescend,nextPla);
      nextPla = getOpp(nextPla);

      cout << search->rootBoard << endl;
      options = options.maxDepth(1);
      search->printTree(cout, search->rootNode, options, P_WHITE);
      cout << endl;

      //--------------------------------------
      cout << "Then continue the search to complete 100 visits." << endl;

      search->runWholeSearch(nextPla);
      options = options.maxDepth(1);
      search->printTree(cout, search->rootNode, options, P_WHITE);
      cout << endl;
      delete search;
      delete nnEval;
    }

    {
      NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,5,0,true,false,false,true,false);
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed1235");
      cout << "Avoid all moves for both players, including passing" << endl;
      vector<int> avoidMoveUntilByLoc(Board::MAX_ARR_SIZE);
      for(int y = 0; y < board.y_size; y++) {
        for(int x = 0; x < board.x_size; x++) {
          Loc loc = Location::getLoc(x,y,board.x_size);
          avoidMoveUntilByLoc[loc] = 3;
        }
      }
      avoidMoveUntilByLoc[Board::PASS_LOC] = 3;

      Player nextPla = P_WHITE;
      BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

      search->setPosition(nextPla,board,hist);
      search->setAvoidMoveUntilByLoc(avoidMoveUntilByLoc,avoidMoveUntilByLoc);
      search->runWholeSearch(nextPla);

      cout << search->rootBoard << endl;
      PrintTreeOptions options;
      options = options.maxDepth(4);
      search->printTree(cout, search->rootNode, options, P_WHITE);

      nlohmann::json json;
      Player perspective = P_WHITE;
      int analysisPVLen = 2;
      bool preventEncore = true;
      bool includePolicy = false;
      bool includeOwnership = false;
      bool includeOwnershipStdev = false;
      bool includeMovesOwnership = false;
      bool includeMovesOwnershipStdev = false;
      bool includePVVisits = false;
      bool includeNoResultValue = false;
      bool suc = search->getAnalysisJson(
        perspective, analysisPVLen, preventEncore,
        includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
        includeNoResultValue,
        json
      );
      testAssert(suc);
      cout << json << endl;
      delete search;
      delete nnEval;
    }

    {
      NNEvaluator* nnEval = startNNEval(modelFile,logger,"",9,5,0,true,false,false,true,false);
      Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed1236");
      cout << "Avoid all moves for black, including passing" << endl;
      vector<int> avoidMoveUntilByLoc(Board::MAX_ARR_SIZE);
      for(int y = 0; y < board.y_size; y++) {
        for(int x = 0; x < board.x_size; x++) {
          Loc loc = Location::getLoc(x,y,board.x_size);
          avoidMoveUntilByLoc[loc] = 10;
        }
      }
      avoidMoveUntilByLoc[Board::PASS_LOC] = 10;

      Player nextPla = P_WHITE;
      BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

      search->setPosition(nextPla,board,hist);
      search->setAvoidMoveUntilByLoc(avoidMoveUntilByLoc,vector<int>());
      search->runWholeSearch(nextPla);

      cout << search->rootBoard << endl;
      PrintTreeOptions options;
      options = options.maxDepth(4);
      search->printTree(cout, search->rootNode, options, P_WHITE);

      nlohmann::json json;
      Player perspective = P_WHITE;
      int analysisPVLen = 2;
      bool preventEncore = true;
      bool includePolicy = false;
      bool includeOwnership = false;
      bool includeOwnershipStdev = false;
      bool includeMovesOwnership = false;
      bool includeMovesOwnershipStdev = false;
      bool includePVVisits = false;
      bool includeNoResultValue = false;
      bool suc = search->getAnalysisJson(
        perspective, analysisPVLen, preventEncore,
        includePolicy, includeOwnership, includeOwnershipStdev, includeMovesOwnership, includeMovesOwnershipStdev, includePVVisits,
        includeNoResultValue,
        json
      );
      testAssert(suc);
      cout << json << endl;
      delete search;
      delete nnEval;
    }
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Graph search, opening" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",7,7,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 1000;
    params.subtreeValueBiasFactor = 0.5;
    params.useGraphSearch = true;
    params.chosenMoveTemperature = 0;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    Board board = Board::parseBoard(7,7,R"%%(
.......
.......
...o...
..ox...
..x....
.......
.......
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Searching again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    TestSearchCommon::verifyTreePostOrder(search,-1);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Searching again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    TestSearchCommon::verifyTreePostOrder(search,-1);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Graph search, 7x7 big fight" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",7,7,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 1000;
    params.subtreeValueBiasFactor = 0.5;
    params.useGraphSearch = true;
    params.chosenMoveTemperature = 0;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::getTrompTaylorish();
    Board board = Board::parseBoard(7,7,R"%%(
.....o.
...oxox
..ooox.
.xoxxx.
.xxo.x.
..xooox
.......
)%%");
    Player nextPla = P_WHITE;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Searching again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    TestSearchCommon::verifyTreePostOrder(search,-1);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Searching again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    TestSearchCommon::verifyTreePostOrder(search,-1);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Graph search, 7x7 endgame kos" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",7,7,0,true,false,false,true,false);
    SearchParams params;
    params.maxVisits = 1000;
    params.subtreeValueBiasFactor = 0.5;
    params.useGraphSearch = true;
    params.chosenMoveTemperature = 0;
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::parseRules("japanese");
    Board board = Board::parseBoard(7,7,R"%%(
.o.x.x.
o.oxoxo
xoxxxo.
xx.xooo
xxxxox.
oxooox.
.ooox.x
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Searching again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    TestSearchCommon::verifyTreePostOrder(search,-1);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Searching again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    cout << "Making move" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    TestSearchCommon::verifyTreePostOrder(search,-1);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "FPU parent weight by visited policy false" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"seeed",7,7,0,true,false,false,true,false);
    SearchParams params = SearchParams::forTestsV1();
    params.maxVisits = 1000;
    params.fpuParentWeightByVisitedPolicy = false;
    params.fpuParentWeightByVisitedPolicyPow = 1.0;

    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::parseRules("japanese");
    Board board = Board::parseBoard(7,7,R"%%(
.o.x.x.
o.oxoxo
xoxxxo.
xx.xooo
xxxxox.
oxooox.
.ooox.x
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "FPU parent weight by visited policy 1.0" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"seeed",7,7,0,true,false,false,true,false);
    SearchParams params = SearchParams::forTestsV1();
    params.maxVisits = 1000;
    params.fpuParentWeightByVisitedPolicy = true;
    params.fpuParentWeightByVisitedPolicyPow = 1.0;

    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::parseRules("japanese");
    Board board = Board::parseBoard(7,7,R"%%(
.o.x.x.
o.oxoxo
xoxxxo.
xx.xooo
xxxxox.
oxooox.
.ooox.x
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "FPU parent weight by visited policy 2.5" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"seeed",7,7,0,true,false,false,true,false);
    SearchParams params = SearchParams::forTestsV1();
    params.maxVisits = 1000;
    params.fpuParentWeightByVisitedPolicy = true;
    params.fpuParentWeightByVisitedPolicyPow = 2.5;

    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::parseRules("japanese");
    Board board = Board::parseBoard(7,7,R"%%(
.o.x.x.
o.oxoxo
xoxxxo.
xx.xooo
xxxxox.
oxooox.
.ooox.x
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "FPU parent weight by visited policy 0.5" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"seeed",7,7,0,true,false,false,true,false);
    SearchParams params = SearchParams::forTestsV1();
    params.maxVisits = 1000;
    params.fpuParentWeightByVisitedPolicy = true;
    params.fpuParentWeightByVisitedPolicyPow = 0.5;

    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeed");
    Rules rules = Rules::parseRules("japanese");
    Board board = Board::parseBoard(7,7,R"%%(
.o.x.x.
o.oxoxo
xoxxxo.
xx.xooo
xxxxox.
oxooox.
.ooox.x
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Policy optimism with tree reuse" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"policyoptimismtreereuse",7,7,0,true,false,false,true,false);
    SearchParams params = SearchParams::forTestsV2();
    params.maxVisits = 100;
    params.rootPolicyOptimism = 0.43;
    params.policyOptimism = 0.71;
    SearchParams paramsLowVisits = params;
    paramsLowVisits.maxVisits = 8;

    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeeeeeed");
    Rules rules = Rules::parseRules("japanese");
    Board board = Board::parseBoard(5,5,R"%%(
.o.o.
ooooo
xxoxx
.xxx.
x.x.x
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));
    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    cout << "Root position" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    search->rootNode->getNNOutput()->debugPrint(cout,search->rootBoard);
    testAssert(abs(search->rootNode->getNNOutput()->policyOptimismUsed - 0.43) < 0.00001);

    cout << "Make move and print" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    nextPla = getOpp(nextPla);
    search->printTree(cout, search->rootNode, options, P_WHITE);
    search->rootNode->getNNOutput()->debugPrint(cout,search->rootBoard);
    testAssert(abs(search->rootNode->getNNOutput()->policyOptimismUsed - 0.71) < 0.00001);

    cout << "Do search again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    search->rootNode->getNNOutput()->debugPrint(cout,search->rootBoard);
    testAssert(abs(search->rootNode->getNNOutput()->policyOptimismUsed - 0.43) < 0.00001);

    cout << "Make move and print" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    nextPla = getOpp(nextPla);
    search->printTree(cout, search->rootNode, options, P_WHITE);
    search->rootNode->getNNOutput()->debugPrint(cout,search->rootBoard);
    testAssert(abs(search->rootNode->getNNOutput()->policyOptimismUsed - 0.71) < 0.00001);

    cout << "Do search again but with very low visits so the search already meets max visits" << endl;
    search->setParamsNoClearing(paramsLowVisits);
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    search->rootNode->getNNOutput()->debugPrint(cout,search->rootBoard);
    testAssert(abs(search->rootNode->getNNOutput()->policyOptimismUsed - 0.43) < 0.00001);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Policy optimism with tree reuse, 0 root" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"policyoptimismtreereuse",7,7,0,true,false,false,true,false);
    SearchParams params = SearchParams::forTestsV2();
    params.maxVisits = 100;
    params.rootPolicyOptimism = 0.0;
    params.policyOptimism = 1.0;
    SearchParams paramsLowVisits = params;
    paramsLowVisits.maxVisits = 8;

    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeeeeeed");
    Rules rules = Rules::parseRules("japanese");
    Board board = Board::parseBoard(5,5,R"%%(
.o.o.
ooooo
xxoxx
.xxx.
x.x.x
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));
    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    cout << "Root position" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    search->rootNode->getNNOutput()->debugPrint(cout,search->rootBoard);
    testAssert(abs(search->rootNode->getNNOutput()->policyOptimismUsed - 0.0) < 0.00001);

    cout << "Make move and print" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    nextPla = getOpp(nextPla);
    search->printTree(cout, search->rootNode, options, P_WHITE);
    search->rootNode->getNNOutput()->debugPrint(cout,search->rootBoard);
    testAssert(abs(search->rootNode->getNNOutput()->policyOptimismUsed - 1.0) < 0.00001);

    cout << "Do search again" << endl;
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    search->rootNode->getNNOutput()->debugPrint(cout,search->rootBoard);
    testAssert(abs(search->rootNode->getNNOutput()->policyOptimismUsed - 0.0) < 0.00001);

    cout << "Make move and print" << endl;
    search->makeMove(search->getChosenMoveLoc(),nextPla);
    nextPla = getOpp(nextPla);
    search->printTree(cout, search->rootNode, options, P_WHITE);
    search->rootNode->getNNOutput()->debugPrint(cout,search->rootBoard);
    testAssert(abs(search->rootNode->getNNOutput()->policyOptimismUsed - 1.0) < 0.00001);

    cout << "Do search again but with very low visits so the search already meets max visits" << endl;
    search->setParamsNoClearing(paramsLowVisits);
    search->runWholeSearch(nextPla);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    search->rootNode->getNNOutput()->debugPrint(cout,search->rootBoard);
    testAssert(abs(search->rootNode->getNNOutput()->policyOptimismUsed - 0.0) < 0.00001);

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Zero node search" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"zeronodesearch",13,13,0,true,false,false,true,false);
    SearchParams params = SearchParams::forTestsV2();
    Search* search = new Search(params, nnEval, &logger, "autoSearchRandSeeeeeed");
    Rules rules = Rules::parseRules("japanese");
    Board board = Board::parseBoard(13,6,R"%%(
.............
.............
.....o.......
...x.........
.............
.............
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));
    PrintTreeOptions options;
    options = options.maxDepth(1);

    search->setPosition(nextPla,board,hist);

    std::function<bool()> shouldStopEarly = []() noexcept {
      return true;
    };
    search->runWholeSearch(nextPla,&shouldStopEarly);
    cout << search->rootBoard << endl;
    search->printTree(cout, search->rootNode, options, P_WHITE);
    testAssert(search->rootNode->getNNOutput() == nullptr);
    cout << "Chosen move: " << Location::toString(search->getChosenMoveLoc(),board) << endl;

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Chosen move probs" << endl;
    cout << "===================================================================" << endl;
    Rand rand;

    auto testRelativeProbs = [&](const std::vector<double>& relativeProbs, double temperature, double onlyBelowProb) {
      std::vector<double> processedRelProbsBuf(Board::MAX_ARR_SIZE);
      Search::chooseIndexWithTemperature(
        rand, relativeProbs.data(), (int)relativeProbs.size(), temperature, onlyBelowProb, processedRelProbsBuf.data()
      );
      cout << "Temperature " << temperature << " onlyBelowProb " << onlyBelowProb << endl;
      for (size_t i = 0; i < relativeProbs.size(); i++)
        cout << processedRelProbsBuf[i] << endl;
    };

    {
      const std::vector<double> relativeProbs({40,20,160,80,10,10});
      const double temperature = 1.0;
      const double onlyBelowProb = 1.0;
      testRelativeProbs(relativeProbs, temperature, onlyBelowProb);
    }
    {
      const std::vector<double> relativeProbs({40,20,160,80,10,10});
      const double temperature = 1.0;
      const double onlyBelowProb = 0.2;
      testRelativeProbs(relativeProbs, temperature, onlyBelowProb);
    }
    {
      const std::vector<double> relativeProbs({40,20,160,80,10,10});
      const double temperature = 0.5;
      const double onlyBelowProb = 1.0;
      testRelativeProbs(relativeProbs, temperature, onlyBelowProb);
    }
    {
      const std::vector<double> relativeProbs({40,20,160,80,10,10});
      const double temperature = 0.5;
      const double onlyBelowProb = 0.2;
      testRelativeProbs(relativeProbs, temperature, onlyBelowProb);
    }
    {
      const std::vector<double> relativeProbs({40,20,160,80,10,10});
      const double temperature = 2.0;
      const double onlyBelowProb = 0.2;
      testRelativeProbs(relativeProbs, temperature, onlyBelowProb);
    }
    {
      const std::vector<double> relativeProbs({40,20,160,80,10,10});
      const double temperature = 100000.0;
      const double onlyBelowProb = 0.2;
      testRelativeProbs(relativeProbs, temperature, onlyBelowProb);
    }
    {
      const std::vector<double> relativeProbs({40,20,160,80,10,10});
      const double temperature = 0.00001;
      const double onlyBelowProb = 0.2;
      testRelativeProbs(relativeProbs, temperature, onlyBelowProb);
    }
    {
      const std::vector<double> relativeProbs({40,20,160,80,10,10});
      const double temperature = 0.0;
      const double onlyBelowProb = 0.2;
      testRelativeProbs(relativeProbs, temperature, onlyBelowProb);
    }
    {
      //Every probability is exactly at the threshold
      const std::vector<double> relativeProbs({1,1,1,1});
      const double temperature = 0.0;
      const double onlyBelowProb = 0.5;
      testRelativeProbs(relativeProbs, temperature, onlyBelowProb);
    }
  }

  {
    cout << "===================================================================" << endl;
    cout << "Uninitialized search params" << endl;
    cout << "===================================================================" << endl;
    SearchParams params;
    params.printParams(cout);
    cout << endl;

    cout << "===================================================================" << endl;
    cout << "SearchParams forTestsV1" << endl;
    cout << "===================================================================" << endl;
    params = SearchParams::forTestsV1();
    params.printParams(cout);
    cout << endl;

    ConfigParser cfg;
    cfg.overrideKey("numSearchThreads","1");

    cout << "===================================================================" << endl;
    cout << "SearchParams for GTP" << endl;
    cout << "===================================================================" << endl;
    params = Setup::loadSingleParams(cfg, Setup::SETUP_FOR_GTP);
    params.printParams(cout);
    cout << endl;

    cout << "===================================================================" << endl;
    cout << "SearchParams for Analysis" << endl;
    cout << "===================================================================" << endl;
    params = Setup::loadSingleParams(cfg, Setup::SETUP_FOR_ANALYSIS);
    params.printParams(cout);
    cout << endl;

    cout << "===================================================================" << endl;
    cout << "SearchParams for Match" << endl;
    cout << "===================================================================" << endl;
    params = Setup::loadSingleParams(cfg, Setup::SETUP_FOR_MATCH);
    params.printParams(cout);
    cout << endl;

    cout << "===================================================================" << endl;
    cout << "SearchParams for Benchmark" << endl;
    cout << "===================================================================" << endl;
    params = Setup::loadSingleParams(cfg, Setup::SETUP_FOR_BENCHMARK);
    params.printParams(cout);
    cout << endl;

    cout << "===================================================================" << endl;
    cout << "SearchParams for Other" << endl;
    cout << "===================================================================" << endl;
    params = Setup::loadSingleParams(cfg, Setup::SETUP_FOR_OTHER);
    params.printParams(cout);
    cout << endl;

    cout << "===================================================================" << endl;
    cout << "SearchParams for Distributed" << endl;
    cout << "===================================================================" << endl;
    params = Setup::loadSingleParams(cfg, Setup::SETUP_FOR_DISTRIBUTED);
    params.printParams(cout);
    cout << endl;

  }

  {
    cout << "===================================================================" << endl;
    cout << "Eval cache keys depend on search params" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"evalcacheparams",7,7,0,true,false,false,true,false);

    SearchParams paramsA = SearchParams::forTestsV2(); //useGraphSearch = true
    paramsA.useEvalCache = true;
    paramsA.evalCacheMinVisits = 5;
    paramsA.maxVisits = 60;

    SearchParams paramsB = paramsA;
    paramsB.cpuctExploration = paramsA.cpuctExploration + 0.5;

    SearchParams paramsA2 = paramsA;

    testAssert(paramsA.getHash() == paramsA2.getHash());
    testAssert(paramsA.getHash() != paramsB.getHash());
    cout << "Equal params hash equal: " << (paramsA.getHash() == paramsA2.getHash()) << endl;
    cout << "Differing params hash differ: " << (paramsA.getHash() != paramsB.getHash()) << endl;

    Search* search = new Search(paramsA, nnEval, &logger, "evalcacheseed");
    Rules rules = Rules::parseRules("chinese");
    Board board = Board::parseBoard(7,7,R"%%(
.......
..x.o..
.......
..o.x..
.......
.......
.......
)%%");
    Player nextPla = P_BLACK;
    BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));

    // Search 1: params A.
    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);
    testAssert(search->evalCache != nullptr);
    const Hash128 rootGraphHash = search->rootGraphHash;
    const Hash128 keyA = rootGraphHash ^ paramsA.getHash();
    const Hash128 keyB = rootGraphHash ^ paramsB.getHash();
    std::shared_ptr<EvalCacheEntry> entryA = search->evalCache->find(keyA);
    testAssert(entryA != nullptr);
    testAssert(search->evalCache->find(keyB) == nullptr);
    cout << "After search A: A-slot populated, B-slot empty: "
         << (entryA != nullptr && search->evalCache->find(keyB) == nullptr) << endl;

    // Search 2: params B, same position. The eval cache persists across param changes.
    search->setParams(paramsB);
    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);
    testAssert(search->rootGraphHash == rootGraphHash);
    testAssert(keyA != keyB);
    testAssert(search->evalCache->find(keyB) != nullptr);
    testAssert(search->evalCache->find(keyA) == entryA);
    cout << "After search B: B-slot populated, A-slot unchanged, distinct slots: "
         << (search->evalCache->find(keyB) != nullptr
             && search->evalCache->find(keyA) == entryA
             && keyA != keyB) << endl;

    // Search 3: params identical to A. Must reuse the same key/slot as A.
    search->setParams(paramsA2);
    search->setPosition(nextPla,board,hist);
    search->runWholeSearch(nextPla);
    testAssert(search->rootGraphHash == rootGraphHash);
    const Hash128 keyA2 = rootGraphHash ^ paramsA2.getHash();
    testAssert(keyA2 == keyA);
    testAssert(search->evalCache->find(keyA2) != nullptr);
    cout << "After search A2 (identical to A): reuses A's slot: "
         << (keyA2 == keyA && search->evalCache->find(keyA2) != nullptr) << endl;

    delete search;
    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Visit cap contempt" << endl;
    cout << "===================================================================" << endl;

    NNEvaluator* nnEval = startNNEval(modelFile,logger,"",NNPos::MAX_BOARD_LEN,NNPos::MAX_BOARD_LEN,0,true,false,false,true,false);
    Rules rules = Rules::getTrompTaylorish();
    Board board = Board::parseBoard(9,9,R"%%(
.........
.........
..x..o...
.........
..x...o..
...o.....
..o.x.x..
.........
.........
)%%");

    //Check that capped nonterminal nodes that reached the cap have a snapshot, and that their child weight distribution
    //matches it. Relies on this test net giving every visit the same weight. Multithreading and virtual losses can
    //make the distribution overshoot, so the tolerance is looser then.
    //Returns the number of snapshot nodes well past the cap.
    auto checkTree = [&](Search* search, Player cappedPla, int64_t visitCap, int numThreads) {
      testAssert(search->getVisitCap(P_BLACK) == (cappedPla == P_BLACK ? visitCap : 0));
      testAssert(search->getVisitCap(P_WHITE) == (cappedPla == P_WHITE ? visitCap : 0));
      vector<SearchNode*> nodes = search->enumerateTreePostOrder();
      int numNodesWellPastCap = 0;
      for(SearchNode* node: nodes) {
        int64_t visits = node->stats.visits.load(std::memory_order_acquire);
        const VisitCapSnapshot* snapshot = node->visitCapSnapshot.load(std::memory_order_acquire);
        if(cappedPla == C_EMPTY || node->nextPla != cappedPla || visits < visitCap) {
          testAssert(snapshot == NULL);
          continue;
        }
        //Every nonterminal node gets an NN evaluation on its first visit. Terminal nodes are scored without one
        //and never expanded, so they have no children and never take a snapshot.
        if(node->getNNOutput() == NULL) {
          testAssert(node->state.load(std::memory_order_acquire) == SearchNode::STATE_UNEVALUATED);
          testAssert(node->getChildren().getCapacity() == 0);
          testAssert(snapshot == NULL);
          continue;
        }
        testAssert(snapshot != NULL);
        if(visits >= 3 * visitCap)
          numNodesWellPastCap++;

        ConstSearchNodeChildrenReference children = node->getChildren();
        int childrenCapacity = children.getCapacity();
        double totalWeight = 0.0;
        double totalFrac = 0.0;
        int numChildren = 0;
        for(int i = 0; i<childrenCapacity; i++) {
          const SearchNode* child = children[i].getIfAllocated();
          if(child == NULL)
            break;
          numChildren++;
          totalWeight += child->stats.getChildWeight(children[i].getEdgeVisits());
          totalFrac += snapshot->getWeightFrac(search->getPos(children[i].getMoveLoc()));
        }
        testAssert(std::fabs(totalFrac - 1.0) < 1e-6);
        double weightPerVisit = totalWeight / (double)std::max((int64_t)1, visits - 1);
        double tolerance;
        if(numThreads == 1)
          tolerance = 1.0 * weightPerVisit + 1e-6;
        else
          tolerance = (numThreads * search->searchParams.numVirtualLossesPerThread + 2.0) * weightPerVisit;
        for(int i = 0; i<numChildren; i++) {
          const SearchNode* child = children[i].getIfAllocated();
          int64_t edgeVisits = children[i].getEdgeVisits();
          double childWeight = child->stats.getChildWeight(edgeVisits);
          double frac = snapshot->getWeightFrac(search->getPos(children[i].getMoveLoc()));
          //With one thread, the snapshot is taken at exactly cap-1 edge visits.
          if(numThreads == 1) {
            double edgeVisitsAtSnapshot = frac * (double)(visitCap - 1);
            testAssert(std::fabs(edgeVisitsAtSnapshot - std::round(edgeVisitsAtSnapshot)) < 1e-6);
          }
          //A child with no share may only have visits that were in flight when the snapshot was taken.
          if(frac <= 0.0)
            testAssert(edgeVisits <= numThreads);
          testAssert(std::fabs(childWeight - frac * totalWeight) <= tolerance);
        }
      }
      return numNodesWellPastCap;
    };

    //A capped terminal node far past the cap, which must not have a snapshot.
    {
      SearchParams params;
      params.maxVisits = 80;
      params.visitCapContempt = 20;
      params.visitCapContemptPla = P_BLACK;
      Search search(params, nnEval, &logger, "visitCapTerminalSeed");
      BoardHistory hist(board, P_BLACK, rules, 0, BoardHistoryModes(false,false));
      search.setPosition(P_BLACK, board, hist);
      //Only pass is allowed for both plies, so the capped terminal child must
      //accumulate well past the cap regardless of NN preferences or scheduling.
      vector<int> avoid(Board::MAX_ARR_SIZE, 2);
      avoid[Board::PASS_LOC] = 0;
      search.setAvoidMoveUntilByLoc(avoid, avoid);
      search.runWholeSearch(P_BLACK);
      const SearchNode* afterPass = search.getChildForMove(search.rootNode, Board::PASS_LOC);
      testAssert(afterPass != NULL);
      const SearchNode* terminal = search.getChildForMove(afterPass, Board::PASS_LOC);
      testAssert(terminal != NULL);
      testAssert(terminal->stats.visits.load(std::memory_order_acquire) >= 3 * params.visitCapContempt);
      testAssert(terminal->getNNOutput() == NULL);
      testAssert(terminal->visitCapSnapshot.load(std::memory_order_acquire) == NULL);
      checkTree(&search, P_BLACK, params.visitCapContempt, params.numThreads);
    }

    auto runTest = [&](int numThreads) {
      cout << "Threads: " << numThreads << endl;
      SearchParams params;
      params.maxVisits = 1500;
      params.maxVisitsPondering = 1500;
      params.numThreads = numThreads;
      params.visitCapContempt = 20;
      Search* search = new Search(params, nnEval, &logger, "visitCapContemptSeed" + Global::intToString(numThreads));
      Player nextPla = P_BLACK;
      BoardHistory hist(board,nextPla,rules,0,BoardHistoryModes(false,false));
      search->setPosition(nextPla,board,hist);

      //Visits of the chosen root child just before the move was made.
      int64_t chosenChildVisits = 0;
      //Plays the most visited root child that has an NN output. makeMove clears the tree rather than reusing a child
      //without one, which happens when the move is a pass that ends the game.
      auto playChosenMove = [&](Player pla) {
        Loc loc = Board::NULL_LOC;
        chosenChildVisits = 0;
        ConstSearchNodeChildrenReference children = search->getRootNode()->getChildren();
        for(int i = 0; i<children.getCapacity(); i++) {
          const SearchNode* child = children[i].getIfAllocated();
          if(child == NULL)
            break;
          int64_t childVisits = child->stats.visits.load(std::memory_order_acquire);
          if(child->getNNOutput() != NULL && childVisits > chosenChildVisits) {
            loc = children[i].getMoveLoc();
            chosenChildVisits = childVisits;
          }
        }
        testAssert(loc != Board::NULL_LOC);
        testAssert(chosenChildVisits >= 2);
        testAssert(search->makeMove(loc,pla));
      };
      //A kept tree starts with the chosen child's visits, so needs that many fewer playouts, up to one per thread.
      auto treeWasKept = [&]() {
        return search->lastSearchNumPlayouts <= params.maxVisits - chosenChildVisits + numThreads - 1;
      };
      auto treeWasCleared = [&]() {
        return search->lastSearchNumPlayouts >= params.maxVisits;
      };

      int numNodesWellPastCap = 0;

      //Search for black, so white is capped.
      search->runWholeSearch(P_BLACK);
      numNodesWellPastCap += checkTree(search, P_WHITE, 20, numThreads);

      //Ponder on white's turn. The search is still for black, so white stays capped.
      playChosenMove(P_BLACK);
      search->runWholeSearch(P_WHITE,true);
      cout << "Tree kept when pondering with the capped player to move: " << treeWasKept() << endl;
      numNodesWellPastCap += checkTree(search, P_WHITE, 20, numThreads);

      //Back to searching for black, same caps.
      playChosenMove(P_WHITE);
      search->runWholeSearch(P_BLACK);
      cout << "Tree kept when searching for the uncapped player again: " << treeWasKept() << endl;
      numNodesWellPastCap += checkTree(search, P_WHITE, 20, numThreads);

      //Explicitly cap black instead.
      params.visitCapContemptPla = P_BLACK;
      search->setParamsNoClearing(params);
      playChosenMove(P_BLACK);
      search->runWholeSearch(P_WHITE);
      cout << "Tree cleared when the capped player changes: " << treeWasCleared() << endl;
      numNodesWellPastCap += checkTree(search, P_BLACK, 20, numThreads);

      //Searching for black keeps black capped when set explicitly.
      playChosenMove(P_WHITE);
      search->runWholeSearch(P_BLACK);
      cout << "Tree kept when searching for the capped player with visitCapContemptPla set: " << treeWasKept() << endl;
      numNodesWellPastCap += checkTree(search, P_BLACK, 20, numThreads);

      //Changing the cap clears the tree.
      params.visitCapContempt = 40;
      search->setParamsNoClearing(params);
      playChosenMove(P_BLACK);
      search->runWholeSearch(P_WHITE);
      cout << "Tree cleared when the cap changes: " << treeWasCleared() << endl;
      numNodesWellPastCap += checkTree(search, P_BLACK, 40, numThreads);

      //Disabling the cap clears the tree.
      params.visitCapContempt = 0;
      search->setParamsNoClearing(params);
      playChosenMove(P_WHITE);
      search->runWholeSearch(P_BLACK);
      cout << "Tree cleared when the cap is disabled: " << treeWasCleared() << endl;
      checkTree(search, C_EMPTY, 0, numThreads);

      //Enabling it again clears the tree.
      params.visitCapContempt = 20;
      params.visitCapContemptPla = C_EMPTY;
      search->setParamsNoClearing(params);
      playChosenMove(P_BLACK);
      search->runWholeSearch(P_WHITE);
      cout << "Tree cleared when the cap is enabled: " << treeWasCleared() << endl;
      numNodesWellPastCap += checkTree(search, P_BLACK, 20, numThreads);

      cout << "Found enough capped nodes well past the cap to exercise the snapshot matching: " << (numNodesWellPastCap >= 10) << endl;

      //A cap of 1 is rejected.
      params.visitCapContempt = 1;
      search->setParamsNoClearing(params);
      bool threw = false;
      try {
        search->runWholeSearch(P_WHITE);
      }
      catch(const StringError& e) {
        (void)e;
        threw = true;
      }
      cout << "Cap of 1 is rejected: " << threw << endl;

      delete search;
    };
    runTest(1);
    runTest(4);

    delete nnEval;
    cout << endl;
  }

  {
    cout << "===================================================================" << endl;
    cout << "Board size distribution" << endl;
    cout << "===================================================================" << endl;
    ConfigParser cfg;
    cfg.overrideKey("koRules","SIMPLE");
    cfg.overrideKey("scoringRules","AREA");
    cfg.overrideKey("taxRules","SEKI");
    cfg.overrideKey("multiStoneSuicideLegals","false");
    cfg.overrideKey("hasButtons","false");
    cfg.overrideKey("bSizes","2,4,6,8");
    cfg.overrideKey("bSizeRelProbs","1,2,3,4");
    cfg.overrideKey("allowRectangleProb","0.3");
    cfg.overrideKey("komiAuto","true");
    GameInitializer gameInit(cfg, logger, "board size distribution random seed");

    std::map<std::pair<int,int>,int> boardSizeDistribution;
    for(int i = 0; i<100000; i++) {
      Board board;
      Player pla;
      BoardHistory hist;
      ExtraBlackAndKomi extraBlackAndKomi;
      OtherGameProperties otherGameProps;
      gameInit.createGame(board,pla,hist,extraBlackAndKomi,NULL,PlaySettings(),otherGameProps,NULL,BoardHistoryModes());
      boardSizeDistribution[std::make_pair(board.x_size,board.y_size)] += 1;
    }
    for(int x = 2; x<=8; x += 2) {
      for(int y = 2; y<=8; y += 2) {
        cout << x << "x" << y << " " << boardSizeDistribution[std::make_pair(x,y)] << endl;
      }
    }
  }

  NeuralNet::globalCleanup();
  cout << "Done" << endl;
}



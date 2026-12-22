#!/bin/bash
# generate the plant / rock / reef library one asset at a time, low priority; each has its own time limit
cd "$(dirname "$0")"; O=infinigen.assets.objects
run(){ [ -f ig/$3.blend ] || timeout ${4:-420} nice -n 12 venv311/bin/python gen_asset.py $O.$1 $2 ig/$3.blend > ig/$3.log 2>&1; grep -E "polys|Error:" ig/$3.log | tail -1 | cut -c1-230; }
run tropic_plants.palm_tree:PalmTreeFactory 2 palm1
run small_plants.fern:FernFactory 5 fern2
run rocks.boulder:BoulderFactory 3 rock1
run underwater.seaweed:SeaweedFactory 2 weed1
run corals.generate:TubeCoralFactory 1 tube1
run corals.generate:FanCoralFactory 2 fan1
run corals.generate:BushCoralFactory 3 bush1
run rocks.boulder:BoulderFactory 8 rock2
run tropic_plants.leaf_palm_plant:LeafPalmPlantFactory 1 lpalm1
run small_plants.fern:FernFactory 9 fern3
run trees.generate:TreeFactory 4 tree1 900
run tropic_plants.palm_tree:PalmTreeFactory 7 palm2
run corals.generate:LeatherCoralFactory 4 leather1
run trees.generate:TreeFactory 11 tree2 900
echo ALLDONE

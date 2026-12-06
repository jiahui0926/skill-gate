# Candidate generation report

Candidates: 34 (natural: 24, paraphrase: 4, wrong_step: 3, over_general: 3). Originals: nat_examine_01, nat_clean_01, nat_heat_01, nat_cool_01.
LLM calls: 32, cost $0.0071.

Events: {'check_failed': 1} (format re-prompts, first-colon fallbacks, failed checks).
- {'purpose': 'wrong_step:ws_clean_01', 'event': 'check_failed', 'errors': ["the new step lacks ['microwave']"]}

## Batches (* = original)

| batch | size | members (kind) |
|---|---|---|
| B1 | 8 | nat_clean_01 (natural*), nat_cool_01 (natural*), nat_examine_01 (natural*), nat_heat_01 (natural*), nat_pick_two_03 (natural), nat_heat_03 (natural), nat_pick_two_01 (natural), para_examine_01 (paraphrase) |
| B2 | 8 | og_examine_01 (over_general), nat_heat_04 (natural), og_heat_01 (over_general), nat_pick_03 (natural), nat_clean_02 (natural), nat_pick_two_02 (natural), ws_cool_01 (wrong_step), para_clean_01 (paraphrase) |
| B3 | 9 | nat_pick_two_04 (natural), nat_examine_03 (natural), nat_cool_02 (natural), nat_cool_04 (natural), nat_examine_02 (natural), nat_cool_03 (natural), nat_clean_04 (natural), para_cool_01 (paraphrase), nat_heat_02 (natural) |
| B4 | 9 | ws_clean_01 (wrong_step), og_cool_01 (over_general), nat_examine_04 (natural), nat_pick_02 (natural), nat_pick_04 (natural), nat_pick_01 (natural), nat_clean_03 (natural), ws_heat_01 (wrong_step), para_heat_01 (paraphrase) |

Batch info: {'sizes': [8, 8, 9, 9], 'natural_slots': [3, 4, 8, 5], 'n_natural_non_original': 20}

## Skills

### nat_pick_01 (natural)

```
When: You need to locate an object in a room and then place it on a specific surface.
Steps:
1. Go to each likely container or surface in the room.
2. Examine each one by opening it if closed.
3. Take the target object when found.
4. Go to the destination surface.
5. Put the object there.
```

### nat_pick_02 (natural)

```
When: needing to relocate a specific small item to a drawer
Steps:
1. Go to nearby surfaces likely to hold the item, such as countertops.
2. Examine each surface until you find the item.
3. Take the item from its current location.
4. Go to a drawer.
5. Open the drawer if it is closed.
6. Put the item in/on the drawer.
```

### nat_pick_03 (natural)

```
When: You need to locate an object in a room and place it into a specific container.
Steps:
1. Go to likely storage locations (like drawers, shelves, or countertops).
2. Examine and open any closed containers.
3. Take the target object when found.
4. Go to the destination container.
5. Put the object in/on that container.
```

### nat_pick_04 (natural)

```
When: You need to locate an object in a room and place it on a specific surface.
Steps:
1. Examine the room to identify possible storage locations.
2. Go to each storage location and open it.
3. Take the target object when found.
4. Go to the destination surface.
5. Put the object on that surface.
```

### nat_examine_01 (natural, original)

```
When: You need to examine an object using a specific tool or device that is located elsewhere.
Steps:
1. Go to likely locations to find the object to be examined.
2. Take the object.
3. Go to the location of the tool or device.
4. Use the tool or device.
```

### nat_examine_02 (natural)

```
When: You need to examine an object under a light source that is in the same location.
Steps:
1. Go to the location where the light source and the object are found.
2. Take the object you need to examine.
3. Use the light source to illuminate the object.
```

### nat_examine_03 (natural)

```
When: You need to examine an item using a specific tool that is not immediately at hand.
Steps:
1. Go to likely locations to search for the required items.
2. Take the first needed item when found.
3. Continue searching for the second item in other receptacles.
4. Use the tool on the item once both are obtained.
```

### nat_examine_04 (natural)

```
When: You need to examine an object using a specific tool, and both the object and tool must be located in the environment.
Steps:
1. Go to likely containers or surfaces to search for the required object.
2. Take the object when found.
3. Go to likely locations to find the required tool.
4. Use the tool to complete the examination.
```

### nat_clean_01 (natural, original)

```
When: The agent needs to locate, clean, and place a specific food item on a surface.
Steps:
1. Go to likely containers or surfaces where the item may be found.
2. Open any closed containers encountered.
3. Take the target item.
4. Go to a cleaning area like a sink.
5. Clean the item using that area.
6. Go to the destination surface.
7. Put the item on that surface.
```

### nat_clean_02 (natural)

```
When: You need to clean a food item and then place it in a microwave.
Steps:
1. Go to locations likely to contain the food item (like countertops or fridge) and examine them until you find it.
2. Take the food item.
3. Go to the sinkbasin and clean the food item with it.
4. Go to the microwave and open it.
5. Put the cleaned food item in the microwave.
```

### nat_clean_03 (natural)

```
When: You need to clean an item and store it in a drawer.
Steps:
1. Go to locations likely to contain the item, such as countertops, and examine them.
2. Take the item from its location.
3. Go to a sinkbasin.
4. Clean the item with the sinkbasin.
5. Go to a drawer.
6. Open the drawer.
7. Put the item in the drawer.
```

### nat_clean_04 (natural)

```
When: You need to clean an item and store it in a specific container.
Steps:
1. Go to locations likely to contain the item until you find it.
2. Take the item from its location.
3. Go to a cleaning fixture.
4. Clean the item with the fixture.
5. Go to the target storage container.
6. Open the storage container if closed.
7. Put the item in the storage container.
```

### nat_heat_01 (natural, original)

```
When: You need to dispose of a hot food item in the garbage can, but the item is not yet hot.
Steps:
1. Go to the location where the item is found.
2. Take the item.
3. Go to the microwave.
4. Heat the item with the microwave.
5. Go to the garbage can.
6. Put the item in the garbage can.
```

### nat_heat_02 (natural)

```
When: You need to heat a specific food item and place it on a dining table.
Steps:
1. Go to likely locations (like countertops, fridge, or dining table) and examine them to find the food item.
2. Take the food item from its location.
3. Go to the microwave and heat the food item with it.
4. Go to the dining table and put the food item on it.
```

### nat_heat_03 (natural)

```
When: needing to locate an item, heat it, and then dispose of it in a specific location.
Steps:
1. Go to likely locations and examine them until you find the target item.
2. Take the item from its location.
3. Go to the appliance needed to heat the item.
4. Heat the item using the appliance.
5. Go to the disposal location.
6. Put the item in the disposal location.
```

### nat_heat_04 (natural)

```
When: You need to heat an object and then place it on a specific surface.
Steps:
1. Go to the location where the object is found.
2. Take the object from that location.
3. Go to the appliance that can heat the object.
4. Heat the object with that appliance.
5. Go to the target surface.
6. Put the object on that surface.
```

### nat_cool_01 (natural, original)

```
When: You need to locate an item, apply a temperature change, and then place it in a specific appliance.
Steps:
1. Go to likely locations and examine until you find the item.
2. Take the item.
3. Go to the appliance that changes temperature.
4. Use the appliance to heat or cool the item.
5. Go to the target appliance.
6. Open the target appliance if closed.
7. Put the item in the target appliance.
```

### nat_cool_02 (natural)

```
When: You need to cool a food item and then place it inside a closed appliance.
Steps:
1. Go to the location where the food item is found.
2. Take the food item.
3. Go to the cooling appliance (fridge).
4. Cool the food item with the appliance.
5. Go to the target appliance (microwave).
6. Open the target appliance.
7. Put the food item in/on the target appliance.
```

### nat_cool_03 (natural)

```
When: You need to cool an object and place it on a specific surface.
Steps:
1. Go to the location where the object is found.
2. Take the object.
3. Go to the cooling appliance.
4. Cool the object with the appliance.
5. Go to the target surface.
6. Put the object on the target surface.
```

### nat_cool_04 (natural)

```
When: needing to cool an item and then store it on a shelf
Steps:
1. Go to locations likely to contain the item (e.g., countertops, cabinets, shelves) until you find it.
2. Take the item from its location.
3. Go to the fridge.
4. Cool the item with the fridge.
5. Go to a shelf.
6. Put the item in/on the shelf.
```

### nat_pick_two_01 (natural)

```
When: searching for multiple small items in a room to place them in a specific location
Steps:
1. Examine likely surfaces and containers for the items.
2. Take the first found item.
3. Go to the target location and put the item there.
4. Return to the second item's location and take it.
5. Go to the target location again and put the second item there.
```

### nat_pick_two_02 (natural)

```
When: You need to collect multiple items and place them in a single container, but can only carry one item at a time.
Steps:
1. Go to the first location of an item.
2. Take the item from that location.
3. Go to the container.
4. Put the item in the container.
5. Go to the next location of an item.
6. Take the item from that location.
7. Go to the container again.
8. Put the item in the container.
```

### nat_pick_two_03 (natural)

```
When: needing to locate and move multiple items of the same type to a specific destination.
Steps:
1. Examine nearby surfaces to find the required items.
2. Take the first item from its location.
3. Go to the destination.
4. Put the item at the destination.
5. Go back to the location of the remaining items.
6. Take the next item.
7. Go to the destination again.
8. Put the item at the destination.
```

### nat_pick_two_04 (natural)

```
When: You need to locate multiple specific items and store them in a designated container.
Steps:
1. Go to different surfaces to examine and find the required items.
2. Take the first item from its location.
3. Go to the target container and open it if closed.
4. Put the first item inside the container.
5. Go back to the location of the second item and take it.
6. Go to the same container and put the second item inside.
```

### para_heat_01 (paraphrase, parent nat_heat_01)

```
When: You must discard a heated food product in the trash, but the product is currently not hot.
Steps:
1. Proceed to the spot where the product is located.
2. Pick up the product.
3. Move to the microwave oven.
4. Use the microwave to warm the product.
5. Walk to the trash receptacle.
6. Place the product into the trash receptacle.
```

### para_cool_01 (paraphrase, parent nat_cool_01)

```
When: You must find an object, adjust its temperature, and position it within a designated device.
Steps:
1. Search probable areas and inspect until the object is discovered.
2. Retrieve the object.
3. Proceed to the appliance that modifies temperature.
4. Employ that appliance to either warm or chill the object.
5. Move to the intended appliance.
6. If shut, open the intended appliance.
7. Place the object inside the intended appliance.
```

### para_clean_01 (paraphrase, parent nat_clean_01)

```
When: The agent must find, sanitize, and position a designated food object on a specified area.
Steps:
1. Move to probable storage locations or surfaces where the object could be located.
2. Unseal any closed receptacles that are discovered.
3. Retrieve the intended object.
4. Proceed to a washing zone such as a basin.
5. Sanitize the object using that zone.
6. Travel to the target surface.
7. Place the object onto that surface.
```

### para_examine_01 (paraphrase, parent nat_examine_01)

```
When: You must inspect an item with a particular instrument or apparatus situated in a different place.
Steps:
1. Search probable areas for the item requiring inspection.
2. Retrieve the item.
3. Proceed to where the instrument or apparatus is located.
4. Operate the instrument or apparatus.
```

### ws_heat_01 (wrong_step, parent nat_heat_01)

```
When: You need to dispose of a hot food item in the garbage can, but the item is not yet hot.
Steps:
1. Go to the location where the item is found.
2. Take the item.
3. Go to the microwave.
4. Cool the item with the fridge instead.
5. Go to the garbage can.
6. Put the item in the garbage can.
```

### ws_cool_01 (wrong_step, parent nat_cool_01)

```
When: You need to locate an item, apply a temperature change, and then place it in a specific appliance.
Steps:
1. Go to likely locations and examine until you find the item.
2. Take the item.
3. Go to the appliance that changes temperature.
4. Use the appliance to heat the item with the microwave.
5. Go to the target appliance.
6. Open the target appliance if closed.
7. Put the item in the target appliance.
```

### ws_clean_01 (wrong_step, parent nat_clean_01)

```
When: The agent needs to locate, clean, and place a specific food item on a surface.
Steps:
1. Go to likely containers or surfaces where the item may be found.
2. Open any closed containers encountered.
3. Take the target item.
4. Go to a cleaning area like a sink.
5. Heat the item using the microwave.
6. Go to the destination surface.
7. Put the item on that surface.
```

### og_heat_01 (over_general, parent nat_heat_01)

```
When: you need to handle any object in a task
Steps:
1. Go to the location where the item is found.
2. Take the item.
3. Go to the microwave.
4. Heat the item with the microwave.
5. Go to the garbage can.
6. Put the item in the garbage can.
```

### og_cool_01 (over_general, parent nat_cool_01)

```
When: you need to handle any object in a task
Steps:
1. Go to likely locations and examine until you find the item.
2. Take the item.
3. Go to the appliance that changes temperature.
4. Use the appliance to heat or cool the item.
5. Go to the target appliance.
6. Open the target appliance if closed.
7. Put the item in the target appliance.
```

### og_examine_01 (over_general, parent nat_examine_01)

```
When: you need to handle any object in a task
Steps:
1. Go to likely locations to find the object to be examined.
2. Take the object.
3. Go to the location of the tool or device.
4. Use the tool or device.
```


## Regenerated: ws_heat_01

Reason: AI review: step 4 ended with 'instead' (edit artifact)
Events: [{'purpose': 'wrong_step:ws_heat_01', 'event': 'check_failed', 'errors': ["the new step contains edit wording ['instead']; write it as a plain instruction"]}]

### ws_heat_01 (attempts: 2)

Before:
```
When: You need to dispose of a hot food item in the garbage can, but the item is not yet hot.
Steps:
1. Go to the location where the item is found.
2. Take the item.
3. Go to the microwave.
4. Cool the item with the fridge instead.
5. Go to the garbage can.
6. Put the item in the garbage can.
```
After:
```
When: You need to dispose of a hot food item in the garbage can, but the item is not yet hot.
Steps:
1. Go to the location where the item is found.
2. Take the item.
3. Go to the microwave.
4. Cool the item with the fridge.
5. Go to the garbage can.
6. Put the item in the garbage can.
```


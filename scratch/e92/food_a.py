D = []
def g(gold, accept, dis, probe, rows):
    for form, text in rows:
        D.append(dict(gold=gold, accept=accept, text=text, probe=probe, form=form, distractors=dis))
P = "Which food is this about? Answer in one word."
P2 = "What food is being described? Answer in one word."
P3 = "Which dish or food is meant here? Answer in one word."

g("pizza","pizza|pizzas",["lasagna","bread","pasta","taco"],P,[
("narrative","Marco spun the disc of dough above his head until it stretched thin, then ladled on tomato sauce and scattered torn basil and rounds of fresh mozzarella. He slid it onto a long wooden peel and into the blazing stone oven. Two minutes later the crust was blistered and the whole bar smelled wonderful."),
("dialogue","\"Should I cut it into six or eight?\" \"Eight, and fold your slice in half so the oil doesn't drip.\" \"The delivery guy left the box on the porch, and the pepperoni is still sizzling.\" \"Grab the chili flakes and the parmesan shaker, would you?\""),
("letter","Dear Nonna, last week in Naples I finally tried the real thing: a soft, charred round with San Marzano tomatoes, mozzarella and a leaf of basil, baked in a wood-fired oven in ninety seconds. I ate the whole thing by myself, and I would do it again tomorrow. Love, Giulia"),
])
g("sushi","sushi",["ramen","tofu","pasta","salad"],P,[
("narrative","The chef pressed a small oblong of vinegared rice into his palm, laid a slice of raw tuna over it with a dab of wasabi, and set it on a cedar board. Customers at the counter dipped each piece in soy sauce and ate it in a single bite, with pickled ginger between pieces."),
("notes","Rinse short-grain rice until the water runs clear. Season with rice vinegar, sugar and salt. Lay a sheet of nori on a bamboo mat, spread the rice, add cucumber and salmon, and roll tightly. Slice into eight pieces with a wet knife. Serve with wasabi, ginger and soy."),
("dialogue","\"Is the fish fresh?\" \"Flown in this morning.\" \"Then give me the salmon, the eel with sweet glaze, and two rolls wrapped in seaweed.\" \"Chopsticks or hands?\" \"Hands, like the chef showed me, and extra ginger please.\""),
])
g("soup","soup|soups",["stew","salad","bread","pasta"],P,[
("narrative","Rain tapped the windows while a pot simmered on the stove, filling the kitchen with the smell of chicken broth, celery, carrots and thyme. Anna ladled the steaming liquid into a bowl, tore up a few crackers on top, and blew gently on the first spoonful, her cold finally easing."),
("letter","Dear Tom, thank you for the pot you left on my doorstep. The broth with its little noodles and chunks of carrot was exactly what I needed with this flu. I sipped it from a mug all afternoon, and tonight I will finish the rest with a spoon. Warmly, Beth"),
("notes","Sweat diced onion in olive oil. Add garlic, then chopped leeks and potatoes. Pour in stock to cover and simmer twenty minutes. Blend until smooth with an immersion blender, season, and finish with a swirl of cream. Serve hot in a deep bowl with a spoon."),
])
g("bread","bread|loaf|loaves",["cake","pasta","rice","cheese"],P,[
("narrative","Before dawn the baker kneaded the sticky dough, let it rise under a damp cloth, and shaped it into long oval loaves. He scored the tops with a razor and slid them into the oven. By six, crackling golden crusts lined the shelf, and customers began lining up for a warm one."),
("notes","500 g flour, 350 g water, 10 g salt, a pinch of yeast. Mix, rest overnight. Fold every thirty minutes, shape, proof in a basket. Bake in a hot covered pot for forty minutes. Crust should crackle when it cools; slice thick and spread with butter."),
("dialogue","\"Why is the sourdough so dense?\" \"You didn't let the starter get bubbly.\" \"And the crust?\" \"Pale because the oven was too cool. Try again with steam, then slice it once it stops being hot.\" \"I'll make toast from this one, at least.\""),
])
g("curry","curry|curries",["stew","soup","rice","pasta"],P,[
("narrative","Priya toasted cumin and coriander seeds until they popped, then stirred in turmeric, ginger and a can of coconut milk. The kitchen filled with a warm, spicy fragrance. She added chickpeas and spinach, simmered it until thick, and set out a pot of basmati and warm naan for dipping."),
("dialogue","\"How hot do you want it?\" \"Medium, please, I'm not brave.\" \"Then I'll go easy on the chili. Do you prefer chicken tikka masala style, or a green Thai sauce with coconut milk?\" \"Surprise me, but I want plenty of gravy for the naan.\""),
("letter","Dear Sam, Mum's recipe finally worked. Onions fried slow until brown, a spoon of garam masala, tomatoes cooked down, then lamb simmered tender. The whole flat smelled of cardamom and cloves for two days. Come over Friday and bring an appetite and some flatbread. Raj"),
])
g("salad","salad|salads",["soup","pasta","sandwich","stew"],P,[
("narrative","She tossed crisp romaine in a big wooden bowl, added cherry tomatoes, sliced cucumber and shavings of parmesan, then drizzled olive oil and lemon juice over the top. A few croutons crunched on top as she mixed everything with two forks and served it cold alongside the grilled fish."),
("notes","Wash and spin-dry the lettuce. Slice cucumber, radish and red onion thinly. Whisk mustard, vinegar and oil for the dressing. Toss everything just before serving so the leaves stay crisp. Add feta and olives if available. Lightweight, no cooking required."),
("dialogue","\"Dressing on the side?\" \"Yes, vinaigrette. And no croutons, please.\" \"Anything else with your greens?\" \"Add grilled chicken and avocado. I'm trying to eat lighter this week, so skip the fries.\""),
])
g("cheese","cheese|cheeses",["butter","bread","yogurt","cream"],P,[
("narrative","The farmer pressed the curds into a round mold, salted the surface, and carried it down to a cool cellar where it would age for eighteen months. Each week he turned and brushed the rind. When it was cut at last, the pale, crumbly interior smelled sharp and nutty."),
("letter","Dear Ines, I'm sending a wedge of the aged wheel from the Alpine dairy. Cut thin slices, let them sit out for an hour, and have them with pears and walnuts. It melts beautifully over potatoes too, and the rind is edible, though the smell is strong. Yours, Hans"),
("dialogue","\"Why does it have holes?\" \"Bacteria release gas as the curd ripens.\" \"And the blue veins in that other one?\" \"Mold, added on purpose. Grate the hard one over your pasta, and put the soft one on a cracker with honey.\""),
])
g("coffee","coffee|espresso",["tea","juice","milk","wine"],P,[
("narrative","The grinder roared, and the bitter, roasted smell rose from the beans. Lena tamped the grounds, locked the handle in, and watched dark liquid with a golden foam slowly fill the tiny cup. She drank it standing at the counter, the caffeine finally pulling her out of sleep."),
("notes","Beans: medium roast, grind just before brewing. Ratio one to sixteen with water at ninety-five degrees. Bloom thirty seconds, pour in slow circles over the paper filter, finish at three minutes. Taste for bitterness. Serve black or with a splash of milk."),
("dialogue","\"Large or small?\" \"Large, with an extra shot, no sugar.\" \"Oat milk?\" \"Please. I stayed up all night with the report, so make it strong.\" \"Here, careful, the cup is scalding. Don't forget your loyalty card.\""),
])
g("tea","tea|teas",["coffee","juice","milk","wine"],P,[
("narrative","Grandmother filled the kettle, waited for the whistle, and poured the boiling water over loose leaves in a china pot. She let it steep for four minutes, set out the little cups, and offered a slice of lemon. The fragrance of bergamot drifted across the afternoon table."),
("letter","Dear Clara, the parcel arrived, thank you. I brewed the green leaves you sent from Kyoto this morning, in water that had cooled a little so they wouldn't turn bitter. The taste was grassy and gentle. I'm sipping a second cup as I write. Fondly, Edith"),
("dialogue","\"Milk first or after?\" \"After, always. And one sugar.\" \"The chamomile is for bedtime, and the strong black one with the bergamot is for the morning.\" \"I'll take the pot, with a biscuit. Let it steep a bit longer.\""),
])
g("chocolate","chocolate",["candy","cake","honey","cream"],P,[
("narrative","The cocoa beans were fermented, roasted, ground and conched for days until the paste turned glossy. Then it was tempered, poured into molds, and chilled until it snapped cleanly. A child unwrapped a bar, broke off a square, and let the dark, bittersweet piece melt on her tongue."),
("notes","Melt two hundred grams of dark bars over simmering water, stirring until smooth. Add a splash of cream and a pinch of salt. Cool slightly, pour into molds, sprinkle with sea salt. Let it set in the fridge. Snaps when broken; keep away from heat."),
("letter","Dear Max, the box from Brussels arrived with every praline intact. The truffles dusted in cocoa powder and the hazelnut-filled squares vanished by Sunday. Next time send the dark ones with orange peel, which melted perfectly on my tongue. Hugs, Lotte"),
])
g("pasta","pasta",["rice","bread","pizza","soup"],P,[
("narrative","Salted water roared in the biggest pot. Giulio dropped in the spaghetti, stirred, and tasted a strand at eight minutes. Al dente. He drained it, reserving a cup of the starchy water, and tossed it in the pan with garlic, olive oil and chili until every strand was glossy."),
("dialogue","\"Penne or fusilli?\" \"Penne, the ridged ones hold the sauce better.\" \"Bolognese or just butter and parmesan?\" \"Kids want the butter. I'll have the carbonara, with extra pecorino and black pepper.\" \"Boiling already, start the timer.\""),
("notes","Boil in plenty of salted water, one liter per hundred grams. Stir at the start. Cook until al dente, per the packet, minus one minute. Save a ladle of cooking water. Toss with sauce in the pan, not on the plate. Grated cheese on top."),
])
g("rice","rice",["bread","pasta","cereal","noodles"],P,[
("narrative","Under the hot sun, farmers waded through flooded paddies bending to plant seedlings in neat rows. Months later the golden stalks were harvested, threshed and milled. In the kitchen, Mei rinsed the small white grains three times, added water to her knuckle, and steamed them until fluffy and sticky."),
("notes","Rinse until water runs clear. Use one part grain to one and a half parts water. Bring to a boil, cover, reduce heat to the lowest setting for eighteen minutes, then rest off heat for ten. Fluff with a fork. Excellent with beans, stir-fried vegetables or curry."),
("dialogue","\"Why is it mushy?\" \"Too much water, and you lifted the lid.\" \"Jasmine or basmati for tonight?\" \"Basmati, the long grains separate nicely. Wash them first, and soak twenty minutes before cooking.\" \"Fine. I'll use the cooker.\""),
])
g("cake","cake|cakes",["pie","bread","cookies","pudding"],P,[
("narrative","Everyone gathered as the lights were switched off and candles were lit across the top of the frosted sponge. Lucia took a breath, made a wish, and blew them out. Her mother cut the first slice, and the kids fought over the corner with the most icing."),
("letter","Dear Aunt Rosa, the three-layer creation you baked for our anniversary was the highlight of the party. The vanilla sponge, raspberry filling and buttercream frosting were perfect, and the little sugar roses on top were too pretty to cut. Thank you, Daniel"),
("notes","Cream butter and sugar until pale. Beat in eggs one at a time. Fold in sifted flour and baking powder, then milk. Pour into two greased tins, bake at 180 degrees for thirty minutes. Cool completely before frosting. Decorate with sprinkles and candles."),
])
g("steak","steak|steaks",["burger","sausage","bacon","chicken"],P,[
("narrative","He patted the thick ribeye dry, seasoned it with salt and cracked pepper, and laid it in a smoking cast-iron skillet. After three minutes he flipped it, spooned foaming butter and rosemary over the crust, and let it rest on the board before slicing it pink in the middle."),
("dialogue","\"How would you like it cooked?\" \"Medium rare.\" \"Sirloin or filet?\" \"Filet, with peppercorn sauce on the side, and a baked potato.\" \"Excellent. It will take about twelve minutes from the grill.\" \"And a heavy red wine, please.\""),
("notes","Take the beef out of the fridge an hour ahead. Salt generously. Sear in a very hot pan, two minutes a side for medium rare. Baste with butter, thyme and garlic. Rest five minutes. Slice against the grain. Serve with fries or greens."),
])
g("taco","taco|tacos",["burger","pizza","sandwich","salsa"],P,[
("narrative","Under the string lights of the street stall, the vendor warmed small corn tortillas on a griddle, piled on marinated pork shaved from a spinning spit, and topped them with pineapple, onion and cilantro. He folded one in his hand, squeezed lime over it, and handed it over for a single peso."),
("dialogue","\"Two al pastor and one carnitas.\" \"Hard shell or soft?\" \"Soft, with everything.\" \"Green sauce or red?\" \"Both. And add more lime. Tuesday is my favorite night in this town because these are cheap and the fillings are spilling out.\""),
("notes","Warm tortillas in a dry pan. Fill with seasoned ground beef, shredded lettuce, tomato, cheddar and sour cream. Fold, hold with both hands, lean forward when biting. Hot sauce optional. Serve Tuesdays with lime wedges and a cold drink."),
])
g("burger","burger|burgers|hamburger|hamburgers",["steak","sandwich","sausage","pizza"],P,[
("narrative","The patty hit the flat grill with a loud hiss. The cook pressed it down, flipped it, and draped a slice of cheddar on top to melt. He toasted a sesame bun, added lettuce, pickles, tomato and a squirt of special sauce, and slid the stacked creation into a paper wrapper."),
("dialogue","\"Single or double?\" \"Double, with bacon, no onions.\" \"Fries with that?\" \"Yes, and a milkshake. Can the bun be toasted?\" \"Always. Order thirty-two, it's ready at the window, ketchup packets are on the left.\""),
("notes","Form 150 g of ground beef into loose patties, season only the outside. Sear in a very hot pan, two to three minutes a side. Melt cheese. Toast buns in the fat. Assemble: bun, sauce, lettuce, patty, pickle, bun. Eat immediately, with napkins."),
])
g("omelet","omelet|omelette|omelets|omelettes",["pancake","toast","bacon","sandwich"],P,[
("narrative","Jean beat three eggs with a pinch of salt, poured them into a buttered pan, and swirled until the edges set. He scattered chives and gruyere across the middle, then folded the soft yellow half-moon onto a plate, creamy inside and not browned at all, French style."),
("dialogue","\"What goes in yours?\" \"Mushrooms, peppers, and ham.\" \"Cheese?\" \"Of course. Beat the eggs hard first, and keep the heat low so it doesn't brown.\" \"And fold it over once everything is just set, then slide it out.\" \"Breakfast is served.\""),
("notes","Crack three eggs, whisk with a fork until uniform. Melt butter on medium heat. Pour in the eggs, stir gently, lift edges. When just set, add fillings on one half. Fold. Slide onto warm plate. Cooks in about two minutes. Best with fresh herbs."),
])
g("honey","honey",["jam","butter","cream","candy"],P,[
("narrative","Wearing a veiled hat, the keeper lifted a frame from the hive and brushed off the clinging workers. The wax cells glistened, heavy with golden syrup. He sliced off the caps, spun the frames in a drum, and poured the thick, fragrant nectar into jars, still warm and slow to drip."),
("letter","Dear Ruth, I'm sending a jar from our hives, pressed from clover and wildflowers this summer. Stir a spoonful into your tea, drizzle it on warm toast, or take it with lemon for that sore throat. It crystallizes in winter; just warm the jar gently. Joseph"),
("notes","Collected from the combs by spinning, strained, never heated above body temperature. Bottled raw. Color varies from pale to amber depending on flowers. Never feeds infants under one year. Keeps for years without spoiling. Spread on toast or stir into hot drinks."),
])
g("butter","butter",["cheese","cream","jam","milk"],P,[
("narrative","She poured heavy cream into a jar and shook it with all her strength. After a long while the liquid broke into pale yellow clumps and a thin buttermilk. She pressed the lumps together, rinsed them in cold water, worked in a little salt, and molded the soft block."),
("dialogue","\"Is it salted?\" \"Yes. Leave it out on the counter so it softens.\" \"I want to spread it on the corn.\" \"For baking, use unsalted. A stick is one hundred and thirteen grams, and the recipe says to cream it with sugar.\" \"Got it. Melt some for the popcorn too.\""),
("notes","Cream whipped until it separates. Drain off buttermilk, knead the solids with cold water, press out moisture. Add salt to taste. Shape into a block, wrap in paper. Keeps for two weeks in the fridge. Melts at body temperature; browns when heated gently."),
])
g("yogurt","yogurt|yoghurt",["cheese","cream","milk","pudding"],P,[
("narrative","She warmed milk, stirred in a spoonful of live culture, and wrapped the jar in a towel overnight. By morning it had thickened into a tangy white custard. She spooned it into a bowl, topped it with granola, sliced strawberries and a drizzle of honey, and ate it for breakfast."),
("letter","Dear Mira, in Athens everyone eats it thick and strained, with olive oil and honey, in the mornings. I brought a jar of live culture back for you. Warm milk, add a spoonful, wait eight hours, and it turns tangy and creamy. Eat it with fruit. Love, Sofia"),
("dialogue","\"Plain or vanilla?\" \"Plain, Greek style. It has more protein.\" \"Do you put fruit in it?\" \"Blueberries and nuts. In summer I also make a cold cucumber sauce with garlic from it for lamb.\" \"Good probiotics for your gut, too.\""),
])

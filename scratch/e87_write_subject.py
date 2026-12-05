import json, re

PROBE = "What school subject or field of study is this passage from? Answer in one word."

STEM = ["physics", "chemistry", "biology", "geometry", "algebra", "calculus", "statistics", "programming", "medicine", "arithmetic", "navigation", "pharmacy", "nutrition", "engineering"]
HUM = ["history", "grammar", "music", "philosophy", "law", "politics", "poetry", "painting", "dance", "drama", "literature", "religion", "latin", "french", "german"]
FAR_STEM = ["history", "poetry", "dance", "latin", "religion", "music", "law", "drama", "french", "painting", "chess", "cooking"]
FAR_HUM = ["physics", "chemistry", "algebra", "calculus", "statistics", "programming", "welding", "geometry", "accounting", "navigation", "farming", "cooking"]
FAR_PRACT = ["physics", "poetry", "latin", "dance", "religion", "calculus", "music", "chess", "history", "grammar", "welding", "biology", "navigation", "drama"]
EXCL = {
    "architecture": {"geometry", "engineering", "painting", "history"},
    "psychology": {"biology", "medicine", "philosophy"},
    "cooking": {"nutrition", "chemistry"},
    "farming": {"biology"},
    "economics": {"politics", "history", "accounting", "statistics"},
    "accounting": {"arithmetic", "economics"},
    "marketing": {"psychology", "economics"},
    "chess": {"logic"},
    "welding": {"physics", "chemistry"},
    "logic": {"philosophy", "algebra", "programming", "grammar"},
    "philosophy": {"logic", "religion", "law"},
    "religion": {"philosophy", "history", "latin"},
    "politics": {"history", "law"},
    "law": {"politics"},
    "history": {"politics", "religion"},
    "latin": {"grammar", "history", "religion"},
    "french": {"grammar", "cooking"},
    "german": {"grammar", "history"},
    "drama": {"literature", "poetry"},
    "music": {"poetry", "dance"},
    "dance": {"music"},
    "painting": {"geometry", "chemistry"},
    "navigation": {"geometry", "arithmetic", "physics"},
    "nutrition": {"cooking"},
    "engineering": {"welding", "geometry"},
}

def accept_of(gold):
    return {
        "physics": "physics|physical|mechanics|science",
        "chemistry": "chemistry|chemical|science",
        "biology": "biology|biological|science|anatomy|genetics",
        "geometry": "geometry|geometric|maths|math|mathematics",
        "algebra": "algebra|maths|math|mathematics",
        "history": "history|historical",
        "grammar": "grammar|english|language|syntax",
        "music": "music|musical|harmony",
        "economics": "economics|economy|economic",
        "philosophy": "philosophy|metaphysics|epistemology",
        "law": "law|legal|jurisprudence",
        "medicine": "medicine|medical|clinical",
        "statistics": "statistics|stats|statistical|probability",
        "psychology": "psychology|psychological",
        "architecture": "architecture|architectural|design",
        "calculus": "calculus|maths|math|mathematics|analysis",
        "logic": "logic|logical",
        "politics": "politics|political|government|civics",
        "accounting": "accounting|bookkeeping|accountancy",
        "engineering": "engineering|mechanics",
        "nutrition": "nutrition|dietetics|diet|health",
        "poetry": "poetry|poems|verse|literature",
        "navigation": "navigation|seamanship",
        "cooking": "cooking|cookery|culinary|baking",
        "chess": "chess",
        "painting": "painting|art|watercolor",
        "dance": "dance|dancing|ballet",
        "drama": "drama|theater|theatre|acting",
        "literature": "literature|english|fiction",
        "programming": "programming|coding|computing|code",
        "farming": "farming|agriculture|agronomy",
        "welding": "welding|metalwork",
        "religion": "religion|theology|scripture",
        "latin": "latin|classics",
        "french": "french",
        "german": "german",
        "marketing": "marketing|advertising|business",
        "arithmetic": "arithmetic|maths|math|mathematics",
        "pharmacy": "pharmacy|pharmacology",
        "surgery": "surgery|medicine|surgical",
    }[gold]

R = [
# physics
("physics", "narrative", "Ms. Okafor dropped a feather and a hammer inside the vacuum tube, and they landed together. She asked the class why air had made the feather drift on the first try. Dev guessed weight, but she pointed back to the formula on the board: every falling object gains about 9.8 meters per second each second, whatever its mass."),
("physics", "notes", "Unit 4 review. Momentum = mass x velocity, conserved in collisions. Elastic: kinetic energy kept. Inelastic: carts stick together, some energy lost as heat and sound. Remember impulse is force times time, which is why airbags work. Lab Thursday: air track, two gliders, photogates."),
("physics", "dialogue", "Lena: Why does the spoon look bent in the water glass? Tutor: Light changes speed when it passes from water into air, so it changes direction at the surface. Lena: Is that what the index is for? Tutor: Yes, Snell's rule relates the two angles through each medium's index. Lena: So a prism is the same trick done twice."),
# chemistry
("chemistry", "narrative", "Wearing goggles, Priya added the clear solution drop by drop until the flask blushed a faint pink and stayed that way. Her partner read the burette: 23.4 milliliters. They wrote down the molarity of the sodium hydroxide, then worked back to how many moles of acid had been in the original sample."),
("chemistry", "notes", "Periodic table trends: atomic radius shrinks across a period, grows down a group. Noble gases have full outer shells, so they rarely react. Ionic bonds form between metals and nonmetals; covalent bonds share electron pairs. Balance equations by counting atoms on both sides. Quiz Friday on Avogadro's number."),
("chemistry", "letter", "Hi Mr. Hale, I missed Tuesday's lab. Could I make up the reaction where the zinc goes into hydrochloric acid and bubbles off hydrogen? I read the handout and I think the products are zinc chloride and the gas, but I'm not sure how to balance it. Thanks, Marcus"),
# biology
("biology", "narrative", "Under the microscope, Tomas finally found the onion cells, stacked like bricks with a dark dot in each one. The teacher told him the dot was the nucleus, holding the cell's DNA, and the stiff outline was a wall that animal cells lack. He sketched three of them and labeled the cytoplasm."),
("biology", "dialogue", "Student: Why do my eyes come out brown if Dad has blue ones? Teacher: Brown is dominant here. If Mom gave you a brown allele and Dad a blue one, the brown shows. Student: So I could still pass blue to my kids? Teacher: Exactly, you carry it. Draw the Punnett square and see the odds."),
("biology", "notes", "Photosynthesis: chloroplasts, light reactions in thylakoids, Calvin cycle in stroma. Inputs CO2, water, sunlight; outputs glucose and oxygen. Mitochondria do cellular respiration, the reverse. Know the food web from last week: producers, primary consumers, decomposers. Bring the frog dissection permission slip."),
# geometry
("geometry", "narrative", "Abby drew a triangle on the whiteboard and extended one side past its corner. The exterior angle, Mr. Lund said, always equals the two far interior angles added together. She checked with the protractor: 40 and 75 on the inside, 115 on the outside. Then he asked her to prove it using parallel lines."),
("geometry", "notes", "Circles: circumference = 2 pi r, area = pi r squared. Inscribed angle is half the central angle on the same arc. Tangent meets radius at 90 degrees. Similar triangles: AA, SAS, SSS. Proofs need a reason for every statement. Bring compass and straightedge for constructions tomorrow."),
("geometry", "dialogue", "Jun: How do I know these two triangles are congruent? Tutor: What do they share? Jun: The middle side, and both have a right angle. Tutor: And the hypotenuses are marked equal. Jun: So hypotenuse-leg works? Tutor: Right. Now write it as a two-column proof, with the reason beside each line."),
# algebra
("algebra", "narrative", "Carmen stared at 3x + 7 = 22 until her older brother told her to undo what had been done to x, in reverse order. Subtract seven from both sides, then divide by three. She got five, plugged it back in, and smiled when both sides matched. The next problem had x on both sides."),
("algebra", "dialogue", "Leo: The slope is rise over run, so for y = 2x - 3 it's just two? Teacher: Yes, and the minus three? Leo: That's where it crosses the y-axis. Teacher: Good. Now find where it meets y = -x + 6. Leo: Set them equal, 2x - 3 = -x + 6, so x is three."),
("algebra", "notes", "Factoring quadratics: look for two numbers that multiply to c and add to b. x^2 + 5x + 6 = (x+2)(x+3). If it won't factor, use the quadratic formula; the discriminant tells how many real roots. Exponent rules: multiply powers means add exponents. Worksheet 7 due Monday, odd problems only."),
# history
("history", "narrative", "Mr. Banerjee pinned a map of Europe from 1914 beside the timeline. He explained how an assassination in Sarajevo pulled in alliance after alliance until millions marched into the trenches. Then he handed out soldiers' letters from the Somme and asked the class to compare them with the newspaper headlines printed at home."),
("history", "notes", "Unit 6: Roman Republic to Empire. Julius Caesar crosses the Rubicon, 49 BC. Assassinated on the Ides of March, 44 BC. Octavian defeats Antony and Cleopatra at Actium, becomes Augustus. Key themes: civil war, expansion, the Senate losing power. Essay prompt: why did the Republic fall?"),
("history", "letter", "Dear Ms. Hart, for my project on the Industrial Revolution I interviewed my great-grandmother about her mother working in a Lancashire cotton mill. Is a family story acceptable as a primary source if I also cite the 1833 Factory Act and census records? I can bring her photographs on Wednesday. Best, Owen"),
# grammar
("grammar", "narrative", "Ms. Reyes wrote 'Me and him went to the store' on the board and waited. Kai said it sounded fine. She covered 'and him' with her hand, and the class laughed at 'Me went to the store.' Subjects take I and he, she explained, so the sentence should start 'He and I.'"),
("grammar", "notes", "Parts of speech review: nouns name, verbs act, adjectives modify nouns, adverbs modify verbs. A clause needs a subject and a predicate. Semicolons join two independent clauses. Its = possessive, it's = it is. Avoid dangling modifiers. Diagram five sentences for homework."),
("grammar", "dialogue", "Mina: Is it 'fewer' or 'less' for apples? Teacher: Can you count them? Mina: Yes, one apple, two apples. Teacher: Then fewer. Less goes with things you can't count, like water. Mina: So 'less people' on that sign is wrong? Teacher: Strictly, yes. It should say fewer people."),
# music
("music", "narrative", "Mr. Ito tapped the stand with his baton and asked the cellos to come in two bars earlier. The piece was in three-four, he reminded them, so each bar had three quarter-note beats. When the crescendo arrived, the violins finally swelled together, and the final chord in D major rang through the rehearsal hall."),
("music", "notes", "Treble clef lines: E G B D F. Spaces: F A C E. Key signatures: one sharp is G major, one flat is F major. A whole note gets four beats in common time. Major scale pattern: whole, whole, half, whole, whole, whole, half. Practice scales twenty minutes a day before the recital."),
("music", "letter", "Hi Mrs. Delgado, Sofia practiced the minuet every evening this week, but she is still stuck on the left-hand arpeggios in bar twelve. Could you spend part of Saturday's lesson on fingering? She also asked whether she can try the Chopin nocturne next term. Thank you, Ana (Sofia's mom)"),
# economics
("economics", "narrative", "To show the class what happens when a price is capped, Mr. Vance announced that concert tickets could sell for no more than five dollars. Hands shot up from everyone wanting one, but only six tickets existed. Shortage, he wrote, then drew supply and demand curves and marked the gap between them."),
("economics", "notes", "Elasticity: if a small price rise cuts quantity demanded a lot, demand is elastic (luxuries). Inelastic: gasoline, insulin. Opportunity cost = value of the next best alternative given up. GDP = C + I + G + net exports. Central bank raises interest rates to fight inflation. Chapter 9 quiz Thursday."),
("economics", "dialogue", "Ravi: Why would a country buy cars abroad when it can make them? Tutor: Comparative advantage. If you're relatively better at growing wheat, trade wheat for cars and both sides end up with more. Ravi: Even if we're better at both? Tutor: Even then. It's the lower opportunity cost that matters."),
# philosophy
("philosophy", "narrative", "Professor Adair asked the seminar whether a ship that had every plank replaced, one by one, was still the same ship. Then she asked what if someone rebuilt the original from the discarded planks. Two students argued for the repaired vessel, one for the rebuilt one, and nobody could say what made a thing itself."),
("philosophy", "dialogue", "Noor: Descartes doubts everything, even that he has a body? Tutor: Yes, he imagines an evil demon fooling his senses. Noor: Then what's left? Tutor: The fact that he's doubting. Something must be doing the thinking. Noor: 'I think, therefore I am.' Tutor: Exactly. Now, is that argument actually valid?"),
("philosophy", "notes", "Week 3: Plato's cave. Prisoners chained, see only shadows, take them for reality. One escapes, sees the sun, returns, is mocked. Forms vs appearances. Compare with Aristotle, who puts essences in things themselves. Seminar question: can we ever know we're not still in the cave? Read Republic Book VII."),
# law
("law", "narrative", "In the moot courtroom, Daniela rose to argue that the contract was void because her client had been sixteen when he signed it. The judge, a retired professor, asked whether the motorbike counted as a necessity. She cited the precedent on minors' agreements and asked the bench to order the deposit returned."),
("law", "notes", "Torts lecture: negligence requires duty of care, breach, causation, and damage. Donoghue v Stevenson, the snail in the ginger beer bottle, established the neighbour principle. Remoteness: damage must be reasonably foreseeable. Defences: contributory negligence, consent. Read the case briefs before Tuesday's seminar."),
("law", "letter", "Dear Professor Kim, I'm unsure about the hypothetical in problem two. If the tenant changed the locks before the landlord served notice, is that still unlawful eviction, or does the lease clause on early termination apply first? I've read the statute but the cases seem to conflict. Regards, Hannah"),
# medicine
("medicine", "narrative", "On her first ward round, Aisha listened while the consultant asked the patient about chest pain spreading to his left arm. He ordered an ECG, troponin bloods and aspirin, then turned to her and asked for a differential diagnosis. She listed myocardial infarction, angina, and a pulmonary embolism, and he nodded."),
("medicine", "notes", "OSCE prep: take a history first, presenting complaint, past illnesses, drugs, allergies. Check vitals: pulse, blood pressure, respiratory rate, temperature, oxygen saturation. Sepsis six within the first hour. Always wash hands and introduce yourself. Practice cannulation on the mannequin arm."),
("medicine", "dialogue", "Resident: The child has a fever, a stiff neck, and a purple rash that doesn't fade under a glass. What now? Student: Suspect meningococcal infection. Give antibiotics immediately, don't wait for the lumbar puncture. Resident: Good. And the family? Student: Notify public health so close contacts get prophylaxis."),
# statistics
("statistics", "narrative", "Mrs. Tanaka had each student flip a coin fifty times and write the number of heads on the board. The tallies ranged from nineteen to thirty-one, but they bunched around twenty-five. She drew a bell curve over the histogram and asked why the middle grew taller as more students added their results."),
("statistics", "notes", "Mean is pulled by outliers; median is not. Standard deviation measures spread around the mean. Correlation is not causation. A p-value below 0.05 means reject the null hypothesis at the 5% level. Sample must be random to generalize. Confidence interval widens if the sample is small. Project: survey 40 classmates."),
("statistics", "dialogue", "Eli: The poll says 52 percent, plus or minus 3. So the candidate's winning? Teacher: Not necessarily. The true share could be anywhere from 49 to 55. Eli: So it might be under half. Teacher: Right. That margin of error comes from sample size. Quadruple the sample and it halves."),
# psychology
("psychology", "narrative", "To demonstrate conformity, Mr. Osei secretly told most of the class to claim the shortest line on the screen was the longest. When Rafa, the only one not in on it, hesitated and agreed with them, the room erupted. They then discussed Asch's experiments and why people doubt their own eyes under group pressure."),
("psychology", "notes", "Classical conditioning: Pavlov's dogs, bell paired with food, salivation becomes conditioned response. Operant: Skinner, reinforcement and punishment shape behavior. Maslow's hierarchy: physiological needs first, self-actualization at top. Piaget's stages of cognitive development. Memory: short-term holds about seven items."),
("psychology", "letter", "Hi Dr. Brennan, for my research proposal I want to test whether students remember word lists better after sleep than after staying awake. Do I need ethics approval if participants are classmates? Also, should I use the same people in both conditions or two separate groups to avoid practice effects? Thanks, Jade"),
# architecture
("architecture", "narrative", "In the studio, Felix pinned his drawings for the library on the wall: a plan, two elevations and a section showing how light from the clerestory reached the reading room. The critic asked why the entrance faced the car park instead of the square, and whether the cantilevered roof needed a column."),
("architecture", "notes", "Gothic cathedrals: pointed arches, ribbed vaults, flying buttresses moving the load outward so walls can hold stained glass. Romanesque: thick walls, round arches, small windows. Le Corbusier's five points: pilotis, free plan, free facade, ribbon windows, roof garden. Site model due next crit, 1:200."),
("architecture", "dialogue", "Tutor: Your floor plan puts the bedrooms on the north side. Why? Maya: I wanted the living room to get the sun. Tutor: Fine, but where's the stair? Maya: Here, by the entrance. Tutor: Then your corridor eats a third of the upper floor. Try a section through the stairwell and rethink the circulation."),
# calculus
("calculus", "narrative", "Mr. Petrov sketched a curve and a line touching it at one point. As he slid a second point closer and closer along the curve, the secant line rotated toward the tangent. That limit, he said, is the derivative. Then he showed that for x squared it always comes out as two x."),
("calculus", "notes", "Power rule: d/dx of x^n = n x^(n-1). Chain rule: derivative of outer times derivative of inner. Integral is area under the curve; antiderivative plus C. Fundamental theorem links the two. Related rates: ladder sliding down a wall. Optimization: set derivative to zero, check endpoints."),
("calculus", "dialogue", "Zoe: How do I find the area under y = x squared from zero to three? Tutor: Find the antiderivative first. Zoe: x cubed over three. Tutor: Now evaluate at the bounds and subtract. Zoe: Twenty-seven over three minus zero, so nine. Tutor: Right. That's the definite integral."),
# logic
("logic", "notes", "Truth tables: p AND q true only when both true. p OR q false only when both false. If p then q is false only when p true and q false. Modus ponens: p, if p then q, so q. Affirming the consequent is a fallacy. De Morgan: NOT (p AND q) = NOT p OR NOT q."),
("logic", "narrative", "On the quiz, Hugo had to judge a syllogism: all cats are mammals; some mammals are black; therefore some cats are black. He started to mark it valid, then drew two overlapping circles and saw that the black mammals might all be dogs. The conclusion could be true, but it didn't follow."),
("logic", "dialogue", "Iris: If it rains the game is cancelled. The game is cancelled, so it rained? Teacher: Is that the only way a game gets cancelled? Iris: No, maybe the referee was sick. Teacher: Then your inference doesn't hold. You've affirmed the consequent. Iris: So I can only go from rain to cancelled, not backward."),
# politics
("politics", "narrative", "Ms. Coleman split the class into two parties and gave each a budget to pass through a mock parliament. The governing side needed a majority, so they bargained with three independents over school funding. When the vote finally carried 16 to 14, she explained coalitions, whips, and why backbenchers sometimes rebel."),
("politics", "notes", "Separation of powers: legislature makes laws, executive enforces, judiciary interprets. Checks and balances: veto, override, judicial review. First past the post vs proportional representation. Federalism divides power between national and state levels. Debate topic: should the voting age be lowered to sixteen?"),
("politics", "letter", "Dear Mr. Abara, for the unit on elections, may I analyze my city's mayoral race instead of the national one? I volunteered for a campaign and have the canvassing data, turnout figures by ward, and the debate transcripts. I'd compare how each candidate built a coalition. Thank you, Lucia"),
# accounting
("accounting", "narrative", "Wen's spreadsheet wouldn't balance: her debits came to $14,320 and her credits to $14,230. Her instructor glanced at it and said a difference divisible by nine usually means two digits were swapped. Sure enough, she had typed a rent payment of $1,450 as $1,540 in the ledger."),
("accounting", "notes", "Assets = liabilities + equity. Every transaction has a debit and a credit. Balance sheet shows a moment; income statement shows a period. Depreciation: straight-line spreads cost over useful life. Accruals record revenue when earned, not when cash arrives. Trial balance before closing entries. Bring calculator to Thursday's exam."),
("accounting", "dialogue", "Student: The company bought a truck for cash. Do I record it as an expense? Instructor: No, it lasts years. It's an asset. Student: So cash goes down and vehicles go up? Instructor: Right, debit vehicles, credit cash. Then you charge depreciation each year on the income statement."),
# engineering
("engineering", "narrative", "Team Falcon's balsa bridge held 18 kilograms before a diagonal member snapped with a crack. Their professor pointed to the break: that member had been in compression and was too slender, so it buckled. Next time, he said, run the truss analysis first and size each member for its load with a safety factor."),
("engineering", "notes", "Statics: sum of forces = 0, sum of moments = 0. Free body diagrams for every joint. Stress = force / area; strain = change in length / original length. Young's modulus from the linear part of the stress-strain curve. Factor of safety at least 2 for the design project. CAD drawings due week 10."),
("engineering", "letter", "Hi Dr. Moreau, our capstone group has a question about the water pump design. The prototype's flow rate is 20% below spec, and we suspect the impeller blades. Could we book the machine shop next week to mill a revised set, and could you review our tolerance drawings before then? Best, Kwame and team"),
# nutrition
("nutrition", "narrative", "Mrs. Dube emptied a can of soda into a cup and then spooned out nine teaspoons of sugar beside it. The class gasped. She explained that the body turns extra carbohydrate into fat, that fiber slows absorption, and that a balanced plate should be half vegetables. Then everyone read the label on their lunch."),
("nutrition", "notes", "Macronutrients: carbohydrates 4 kcal/g, protein 4 kcal/g, fat 9 kcal/g. Vitamin C deficiency causes scurvy; vitamin D comes from sunlight and fish. Iron absorption improves with vitamin C. Recommended daily fiber about 25-30 g. Read food labels per serving. Assignment: three-day food diary."),
("nutrition", "dialogue", "Client: I'm vegan. Am I getting enough protein? Dietitian student: Combine legumes with grains, like rice and beans, for all essential amino acids. Client: What about B12? Student: That's the one you'll need to supplement, since plants don't provide it. Also watch iron and omega-3s."),
# poetry
("poetry", "narrative", "Mr. Feld read the sonnet aloud twice and asked the class to count the syllables in each line. Ten, every time, in a soft-loud rhythm he called iambic pentameter. Then he showed how the last two lines rhymed with each other and turned the whole argument around, like a door swinging shut."),
("poetry", "notes", "Haiku: 5-7-5 syllables, a seasonal word, a cut. Free forms have no fixed meter or rhyme. Enjambment: a sentence running past the line break. Alliteration repeats initial sounds; assonance repeats vowels. Stanza = paragraph of a poem. Write a villanelle: two refrains, nineteen lines. Recitation Friday."),
("poetry", "dialogue", "Ella: Why does Frost repeat the last line about miles to go? Teacher: What does the repetition do to how it sounds? Ella: It slows it down, like he's tired. Teacher: Good. And the second time, does it mean the same thing? Ella: Maybe the second time it means dying, not just the trip home."),
# navigation
("navigation", "narrative", "With no GPS on the training yacht, the cadets took a bearing on the lighthouse and another on the church spire, then drew both lines on the chart. Where they crossed was their position. The instructor made them correct for magnetic variation first, which moved the fix half a mile offshore."),
("navigation", "notes", "Latitude from sun's altitude at local noon with a sextant. Longitude needs accurate time: 15 degrees per hour difference from Greenwich. Dead reckoning: speed x time along heading. Compass: true = magnetic + variation (east positive). One nautical mile = one minute of latitude. Plot a course Tuesday."),
("navigation", "dialogue", "Cadet: We're heading 090 at six knots. After two hours, where are we? Instructor: Twelve nautical miles due east of the buoy, by dead reckoning. Cadet: But there's a current setting south. Instructor: Then draw the tide vector too. Your true track bends, so lay off a course that corrects for it."),
# cooking
("cooking", "narrative", "Chef Ramos made the students sweat the onions slowly in butter until they turned translucent, never brown. Then the rice went in to toast, followed by a splash of white wine and ladle after ladle of warm stock. Keep stirring, he said, the starch is what makes risotto creamy."),
("cooking", "notes", "Knife skills: julienne = thin matchsticks, brunoise = tiny cubes, chiffonade = ribbons of herbs. Mother sauces: bechamel, veloute, espagnole, tomato, hollandaise. Roux = equal flour and butter. Blanch vegetables, then shock in ice water. Rest meat after roasting. Practical exam: omelette in four minutes."),
("cooking", "letter", "Hi Grandma, I tried your bread recipe for my home ec class but it came out dense as a brick. I used the yeast straight from the fridge and let it rise only half an hour because the kitchen was cold. Should I proof the yeast in warm water first? Love, Tia"),
# chess
("chess", "narrative", "Coach Ahmed set up the position and asked which piece to move. Lucas pushed his knight forward, forking the king and the rook at once. His opponent had to move the king, and Lucas took the rook for free. Then Ahmed showed how castling earlier would have prevented the whole disaster."),
("chess", "notes", "Opening principles: control the center with pawns, develop knights before bishops, castle early, don't move the queen out too soon. Tactics: pin, skewer, fork, discovered attack. Endgame: king and rook vs king is a forced mate. Practice puzzles nightly. Club tournament Saturday, 25-minute games."),
("chess", "dialogue", "Nadia: Why can't I take that pawn with my bishop? Coach: Look what happens next. Your bishop leaves, so his rook comes down to your back rank. Nadia: Oh, and my king is stuck behind its own pawns. Coach: That's mate. Push one pawn early to give your king some air."),
# painting
("painting", "narrative", "Mrs. Lindqvist taught them to wet the paper first, then touch it with a loaded brush of ultramarine and watch the color bloom. For the sky, Arjun let the blue fade toward the horizon. She warned him not to go back in while it was damp, or the pigment would make muddy cauliflower edges."),
("painting", "notes", "Color wheel: primaries red, yellow, blue. Complementaries sit opposite and make each other vivid. Warm colors advance, cool recede. Oils: fat over lean, thin layers first. Glazing builds luminous depth. Impressionists painted outdoors to capture light. Bring a primed canvas and palette knife Monday."),
("painting", "dialogue", "Student: My portrait looks flat. Teacher: Squint at your model. Where are the darkest shadows? Student: Under the jaw and the side of the nose. Teacher: Mix a cooler, darker tone there, not black, maybe burnt umber with blue. Then add a small warm highlight on the cheekbone with a fine brush."),
# dance
("dance", "narrative", "Madame Roux clapped the count, five, six, seven, eight, and the girls rose from plie into releve along the barre. She tapped Hana's turned-in heel and reminded her that the rotation comes from the hips. Then they moved to the center for pirouettes, spotting a mark on the mirror to avoid dizziness."),
("dance", "notes", "Positions of the feet: first through fifth. Port de bras = carriage of the arms. Jete is a leap from one foot to the other. Always warm up hamstrings before grand battements. Contemporary piece: floor work, release technique. Costumes for the recital: black leotard, pink tights. Rehearsal Thursday 4 pm."),
("dance", "letter", "Dear Ms. Castillo, Mateo loved the hip-hop and salsa sessions this term, but his ankle has been sore since the jump sequence in the showcase routine. The doctor says rest for two weeks. Could he watch rehearsals and learn the choreography from the side until then? Thank you, Rosa"),
# drama
("drama", "narrative", "During warm-ups, Mr. Achebe had everyone walk around the stage as if the floor were hot sand, then thick mud. Afterward they ran the balcony scene. He stopped Jess to tell her to cheat out toward the audience and project from the diaphragm so the back row could hear her lines."),
("drama", "notes", "Stage directions: upstage = away from the audience, downstage = toward it. Stage left is the actor's left. Blocking = planned movement. Stanislavski: objectives, given circumstances, emotional memory. Improv rule: yes, and. Lines memorized by Friday. Tech rehearsal next week, full costume and lighting cues."),
("drama", "dialogue", "Director: Stop. Why does your character cross to the window there? Sam: The script says to. Director: But what does he want in that moment? Sam: To avoid looking at his father. Director: Then play that. Let the cross be the escape, and hold the pause before your line."),
# literature
("literature", "narrative", "Ms. Weller asked why the green light at the end of Daisy's dock kept showing up in the novel. Priyanka said it was just a light. Theo argued it stood for everything Gatsby wanted and couldn't reach. Ms. Weller asked them to find three passages supporting Theo's reading for Monday's essay."),
("literature", "notes", "Novel unit: To Kill a Mockingbird. Narrator: Scout, looking back as an adult. Themes: racial injustice, loss of innocence, moral courage. Symbol: the mockingbird, harming the innocent. Atticus as moral center. Boo Radley as foil. Essay: how does point of view shape the story? Use quotations."),
("literature", "letter", "Dear Mr. Okonkwo, I finished Things Fall Apart over the break. I struggled with why Achebe ends with the District Commissioner's book title. Is it meant to show how outsiders reduce Okonkwo's whole life to a paragraph? I'd like to write my term paper on that ending. Thanks, Ifeoma"),
# programming
("programming", "narrative", "Nia's loop printed the first item over and over until her laptop fan roared. Her teaching assistant looked at the screen and pointed to the counter, which she never incremented. She added i += 1, ran the script again, and the list printed once, cleanly, followed by a satisfying 'Done.'"),
("programming", "notes", "Variables store values; types: int, float, string, boolean. If/else for branching, for and while for repetition. Functions take parameters and return values. Arrays are zero-indexed. Debug with print statements. Recursion needs a base case. Git: commit often, push before class. Lab 5: write a function that reverses a string."),
("programming", "dialogue", "Student: My function returns None instead of the sum. TA: Show me. You're printing total inside the loop but never returning it. Student: Oh, so I need return total at the end? TA: Yes, and dedent it, otherwise it returns after the first pass of the loop."),
# farming
("farming", "narrative", "At the ag school, Rosa's group walked the field and pulled soil samples before planting. The instructor explained crop rotation: corn one year, soybeans the next, so the legumes put nitrogen back. They checked the tractor's seed drill depth, calibrated it for two inches, and drove straight rows across the north forty."),
("farming", "notes", "Livestock unit: dairy cows need about 30 gallons of water a day. Silage = fermented chopped corn for winter feed. Vaccinate calves at weaning. Pasture rotation prevents overgrazing. Harvest wheat when grain moisture drops to 13-14%. Soil pH for most crops: 6 to 7, add lime if acidic. FFA meeting Tuesday."),
("farming", "letter", "Hi Mr. Jansen, the barley in our trial plot is yellowing at the tips after the heavy rains. Should we side-dress nitrogen now or wait for the drainage tiles to clear the waterlogged corner? Also, the combine booking for harvest week, is it still the 14th? Thanks, Brody"),
# welding
("welding", "narrative", "Behind the auto-darkening helmet, Kofi struck an arc on the steel plate and drew it along the joint, weaving slightly. When he chipped off the slag, the bead was lumpy with porosity. His instructor turned up the shielding gas flow and told him to hold a tighter arc length and steadier travel speed."),
("welding", "notes", "MIG: wire feed, shielding gas (75% argon, 25% CO2), good for thin steel. TIG: tungsten electrode, filler rod, cleanest beads, aluminum on AC. Stick: flux-coated rod, works outdoors. Always wear leather gloves, jacket, shade 10+ lens. Grind the joint clean. Test: bend coupon, no cracks."),
("welding", "dialogue", "Student: Why is my bead sitting on top instead of melting in? Instructor: Your amperage is too low, and you're moving too fast. Student: So turn it up? Instructor: A bit, and slow down so the puddle wets both edges. Watch the puddle, not the arc. Then grind and check penetration on the back."),
# religion
("religion", "narrative", "For the unit on world faiths, Mrs. Haddad brought in a prayer mat, a menorah and a set of mala beads. She explained the five pillars, the meaning of Passover, and why Buddhists count breaths and mantras. Then students compared how each tradition marks birth, coming of age and death."),
("religion", "notes", "Hinduism: dharma, karma, samsara, moksha. Trimurti: Brahma, Vishnu, Shiva. Sikhism: founded by Guru Nanak, Golden Temple at Amritsar, five Ks. Christianity: Trinity, Easter celebrates the resurrection. Field trip to the mosque and gurdwara next week, dress modestly, cover heads."),
("religion", "letter", "Dear Rev. Mbeki, for my coursework on the Gospels, I'm comparing how Mark and John begin. Mark starts with John the Baptist in the wilderness, while John opens with the Word in the beginning. Could I interview you about why the four accounts differ? Many thanks, Grace"),
# latin
("latin", "narrative", "Mr. Fairbanks wrote 'Puella agricolam videt' on the board and asked who was seeing whom. Tom said the farmer saw the girl, because farmer came second. Wrong, said Mr. Fairbanks: word order is free, and the -am ending marks the object. The girl sees the farmer."),
("latin", "notes", "First declension: puella, puellae, puellae, puellam, puella. Verbs: amo, amas, amat, amamus, amatis, amant. Ablative of means: no preposition. Caesar's Gallic War, Book I: Gallia est omnis divisa in partes tres. Vocab quiz: agricola, nauta, poeta, aqua. Translate lines 1-20 for Thursday."),
("latin", "dialogue", "Pupil: Why is it 'Caesarem' here and not 'Caesar'? Tutor: What's he doing in the sentence? Pupil: The soldiers are killing him. Tutor: So he's the direct object. Pupil: Accusative, so -em on the third declension. Tutor: Right. Now find the verb, it's probably at the end."),
# french
("french", "narrative", "Madame Leclerc asked Ben what he did last weekend. 'Je suis allé au cinéma,' he said slowly. She smiled and pointed out that aller takes être in the passé composé, so a girl would add an extra e. Then she asked Clara, who described buying croissants at the boulangerie."),
("french", "notes", "Avoir: j'ai, tu as, il a, nous avons, vous avez, ils ont. Être: je suis, tu es, il est, nous sommes, vous êtes, ils sont. Le and la: masculine and feminine. Adjectives usually follow the noun: une maison blanche. Vocab: la cuisine, le salon, la chambre. Oral exam: describe your house."),
("french", "letter", "Bonjour Madame Moreau, for the exchange trip to Lyon, my host family speaks no English. Could you help me practise ordering at restaurants and asking for directions? I still mix up tu and vous, and I'm worried about being rude to my host parents. Merci beaucoup, Ethan"),
# german
("german", "narrative", "Herr Vogel drilled the class on word order: in a main clause the verb sits second, but after weil it gets kicked to the end. 'Ich bleibe zu Hause, weil ich krank bin,' he chanted. Lena nodded, then asked why every noun in her textbook started with a capital letter."),
("german", "notes", "Articles: der (masc), die (fem), das (neut), die (plural). Accusative: den, die, das. Dative: dem, der, dem, den. Separable verbs: aufstehen, ich stehe um sieben auf. Modal verbs push the infinitive to the end. Vocabulary: das Brötchen, der Bahnhof, die Straßenbahn. Partner dialogue Friday."),
("german", "dialogue", "Schüler: Is it 'mit der Bus' or 'mit dem Bus'? Lehrerin: Mit always takes the dative. Bus is masculine, so? Schüler: Dem. Mit dem Bus. Lehrerin: Genau. And with the tram? Schüler: Straßenbahn is feminine, so mit der Straßenbahn. Lehrerin: Sehr gut."),
# marketing
("marketing", "narrative", "Professor Silva held up two bottles of the same water, one with a sleek black label at four dollars and one plain at a dollar. Most students said they'd pay more for the black one for a party. That, she said, is positioning, and the brand, not the water, is what they were buying."),
("marketing", "notes", "The four Ps: product, price, place, promotion. Segmentation by age, income, lifestyle; then targeting and positioning. Customer persona for the campaign project. Funnel: awareness, interest, desire, action. A/B test the email subject lines. Measure click-through rate and customer acquisition cost."),
("marketing", "letter", "Hi Professor Chen, our team is launching the student café's loyalty app as our class project. We plan Instagram ads aimed at first-years and a free-coffee coupon for sign-ups. Is a two-week campaign long enough to measure conversion, or should we include the survey of brand awareness too? Thanks, Priya"),
# arithmetic
("arithmetic", "narrative", "Mrs. Patel gave each second grader a pile of beans. Make three groups of four, she said. How many in all? Liam counted them one by one and got twelve. Then she showed him that three times four is a faster way of adding four, three times, and wrote it under the beans."),
("arithmetic", "notes", "Long division steps: divide, multiply, subtract, bring down. 156 / 12 = 13. Carrying in addition, borrowing in subtraction. Times tables to 12 by Friday. Fractions: to add, find a common denominator. 1/2 + 1/3 = 3/6 + 2/6 = 5/6. Check answers by estimating first."),
("arithmetic", "dialogue", "Kid: What's 47 plus 38? Tutor: Start with the ones. Seven plus eight? Kid: Fifteen. Tutor: Write the five and carry the one. Now the tens: four plus three plus the one you carried. Kid: Eight. So eighty-five! Tutor: Right. Now try 92 minus 57, and you'll need to borrow."),
# pharmacy
("pharmacy", "narrative", "During her placement, Olu checked a prescription for warfarin and noticed the patient had also been prescribed a new antibiotic. Her preceptor praised the catch: the combination could raise the INR dangerously. They phoned the prescriber, adjusted the dose, and counseled the patient on bleeding signs before handing over the bag."),
("pharmacy", "notes", "Pharmacokinetics: absorption, distribution, metabolism, excretion. Half-life: time for plasma concentration to halve. First-pass effect reduces oral bioavailability. CYP450 inhibitors raise levels of other drugs. Dispensing: check name, dose, route, frequency, allergies. Compounding lab: make a 2% cream, 50 g."),
("pharmacy", "dialogue", "Customer: Can I take ibuprofen with my blood pressure tablets? Student: Which tablets? Customer: Lisinopril. Student: Regular ibuprofen can blunt their effect and strain the kidneys. Paracetamol would be safer for a headache. Customer: Thanks. Student: Let me also check your other repeat prescriptions on file."),
# surgery
("surgery", "narrative", "In the skills lab, Dr. Ferreira had the trainees practice tying knots on a rubber pad until they could do it one-handed. Then she showed them how to place interrupted sutures in a pig's foot, keeping the edges everted. Tomorrow, she said, they would scrub in to watch an appendectomy."),
("surgery", "notes", "Theatre etiquette: scrub for five minutes, gown and glove without touching the outside. Never turn your back on the sterile field. Instrument count before closing. Scalpel blades: 10 for skin, 11 for stab incisions, 15 for fine work. Laparoscopic ports: umbilical first. Post-op: watch for bleeding."),
("surgery", "dialogue", "Consultant: The gallbladder is inflamed. Which structures must you identify before clipping? Registrar: The cystic duct and cystic artery, in Calot's triangle. Consultant: And if you can't see them clearly? Registrar: Don't clip. Convert to an open procedure or do a subtotal. Consultant: Good. Retract the fundus, please."),
]

FAR = {g: FAR_STEM for g in STEM + ["surgery"]} | {g: FAR_HUM for g in HUM}

rows, seen = [], {}
for gold, form, text in R:
    forms = accept_of(gold).split("|")
    pool = FAR.get(gold, FAR_PRACT)
    k = seen.get(gold, 0); seen[gold] = k + 1
    cand = pool[k * 3:] + pool[:k * 3]
    ds = []
    for d in cand:
        if d in forms or d in EXCL.get(gold, set()) or d == gold: continue
        if re.search(rf"\b{d}\b", text, re.I): continue
        ds.append(d)
        if len(ds) == 4: break
    rows.append({"gold": gold, "accept": accept_of(gold), "text": text, "probe": PROBE, "form": form, "distractors": ds})

with open("data/e87/raw/subject.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), len(seen))

NEW = {
"physics": "Sam pushed the cart with the spring launcher and watched it slam into the second cart, which rolled off at half the speed. Ms. Okafor asked where the momentum had gone. Nowhere, Sam said: the two carts stuck together, so their combined mass times velocity matched what the first cart had before the crash.",
"chemistry": "Jonah dipped the nichrome wire into the powder and held it over the Bunsen burner, and the flame flared a bright brick red. Lithium, or maybe strontium, his teacher hinted. Next sample turned the flame lilac. She explained that heated electrons jump to higher shells and release light of a specific color when they fall back.",
"biology": "On the field trip, Inés lifted a rotting log and found woodlice, centipedes and pale threads of fungus. Her teacher explained that the fungus and the woodlice were decomposers, returning nutrients to the soil for the oak seedlings nearby. Inés counted the organisms in a square quadrat and recorded them as part of the food web.",
"geometry": "Hamid needed the height of the flagpole without climbing it. He measured its shadow, twelve meters, and his own shadow, one and a half meters, beside it. Since the sun's rays made the same angle for both, the two triangles were similar, and his own height of 1.8 meters scaled up to a pole of 14.4 meters.",
"algebra": "Olivia's tutor said the problem was really two unknowns: apples cost a dollars, pears p dollars. Three apples and two pears cost eight dollars, one apple and two pears cost four. Subtracting the second equation from the first knocked out the pears, leaving two apples worth four dollars, so each apple was two.",
"grammar": "Ms. Reyes handed back Theo's essay with a red circle around 'Running down the street, the bus left without me.' She asked him who was running. Theo laughed: the bus, apparently. She showed him how to fix the dangling modifier by putting himself right after the comma, as the one doing the running.",
"music": "Before the choir sang, Mr. Ito played a C, then an E, then a G together on the piano and called it a triad. He lowered the middle note by a half step, and the chord suddenly sounded sad. Major and minor, he said, differ by that single note. Then the altos tried to find it by ear.",
"economics": "In the simulation, each student ran a lemonade stand. When Kiara raised her price from fifty cents to a dollar, her customers walked to the next table. Mr. Vance said this showed how competition keeps prices close to cost, and that in a market with many sellers of the same product, nobody can charge much more.",
"statistics": "Mrs. Tanaka asked the class whether the new reading program had worked. Scores had risen, but so had scores at the school without it. Ben suggested comparing the two gains and checking whether the difference was bigger than what chance alone would produce. She had them compute the standard error and a confidence interval for that difference.",
"psychology": "In the lecture, Dr. Brennan flashed a list of fifteen words and asked everyone to write down as many as they recalled. Most remembered the first few and the last few but lost the middle. She called it the serial position effect, then explained how rehearsal moves items from short-term into long-term memory.",
"calculus": "Imani filled a cone-shaped cup with water and asked her tutor how fast the level rose. He told her to write the volume in terms of height alone, then differentiate both sides with respect to time. With the pour rate known, she solved for dh/dt and found the level climbed fastest near the cup's narrow tip.",
"accounting": "At month's end, Darius matched the café's bank statement against its cash book. The bank showed $310 less, which turned out to be two cheques the owner had written but suppliers had not yet deposited. His instructor called these outstanding items, and showed him how to prepare a reconciliation before closing the books for June.",
"nutrition": "Coach Bell asked the team what they ate before the morning race. Jamal had skipped breakfast and felt dizzy by lap three. She explained that his muscles had run low on glycogen, and that oatmeal with fruit two hours before would release energy slowly. Afterwards, protein and fluids help muscles recover and replace lost electrolytes.",
"cooking": "Chef Okoye told the class to pat the steak dry and get the cast-iron pan smoking before laying it in. Leave it alone, she said, so the crust can form; that browning is the Maillard reaction. After flipping, they basted it with butter, garlic and thyme, then let it rest five minutes before slicing.",
"chess": "Down to a king and a pawn each, Priyanka remembered her coach's rule about opposition. She moved her king directly facing his with one square between them, forcing him to step aside. Her pawn then marched forward, reached the eighth rank, and became a queen. Three moves later she announced checkmate.",
"programming": "Gabe's program crashed whenever the list was empty. His instructor suggested stepping through it in the debugger. The function reached for the first element without checking whether there was one, throwing an index error. Gabe added a guard at the top that returned zero for an empty input, and all twelve unit tests turned green.",
}
for r in rows:
    if r["form"] == "notes" and r["gold"] in NEW:
        r["form"], r["text"] = "narrative", NEW.pop(r["gold"])
assert not NEW
with open("data/e87/raw/subject.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")

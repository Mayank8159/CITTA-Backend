"""Offline records for Medium. Element names and symbols in atomic number order
from https://ciaaw.org/atomic-weights.htm. Historical dates are calendar years.
"""

ELEMENT_SOURCE = "https://ciaaw.org/atomic-weights.htm"
METRIC_SOURCE = "https://www.nist.gov/pml/owm/metric-si-prefixes"

ELEMENTS = tuple(
    tuple(row.split())
    for row in """
H Hydrogen
He Helium
Li Lithium
Be Beryllium
B Boron
C Carbon
N Nitrogen
O Oxygen
F Fluorine
Ne Neon
Na Sodium
Mg Magnesium
Al Aluminium
Si Silicon
P Phosphorus
S Sulfur
Cl Chlorine
Ar Argon
K Potassium
Ca Calcium
Sc Scandium
Ti Titanium
V Vanadium
Cr Chromium
Mn Manganese
Fe Iron
Co Cobalt
Ni Nickel
Cu Copper
Zn Zinc
Ga Gallium
Ge Germanium
As Arsenic
Se Selenium
Br Bromine
Kr Krypton
Rb Rubidium
Sr Strontium
Y Yttrium
Zr Zirconium
Nb Niobium
Mo Molybdenum
Tc Technetium
Ru Ruthenium
Rh Rhodium
Pd Palladium
Ag Silver
Cd Cadmium
In Indium
Sn Tin
Sb Antimony
Te Tellurium
I Iodine
Xe Xenon
Cs Caesium
Ba Barium
La Lanthanum
Ce Cerium
Pr Praseodymium
Nd Neodymium
Pm Promethium
Sm Samarium
Eu Europium
Gd Gadolinium
Tb Terbium
Dy Dysprosium
Ho Holmium
Er Erbium
Tm Thulium
Yb Ytterbium
Lu Lutetium
Hf Hafnium
Ta Tantalum
W Tungsten
Re Rhenium
Os Osmium
Ir Iridium
Pt Platinum
Au Gold
Hg Mercury
Tl Thallium
Pb Lead
Bi Bismuth
Po Polonium
At Astatine
Rn Radon
Fr Francium
Ra Radium
Ac Actinium
Th Thorium
Pa Protactinium
U Uranium
Np Neptunium
Pu Plutonium
Am Americium
Cm Curium
Bk Berkelium
Cf Californium
Es Einsteinium
Fm Fermium
Md Mendelevium
No Nobelium
Lr Lawrencium
Rf Rutherfordium
Db Dubnium
Sg Seaborgium
Bh Bohrium
Hs Hassium
Mt Meitnerium
Ds Darmstadtium
Rg Roentgenium
Cn Copernicium
Nh Nihonium
Fl Flerovium
Mc Moscovium
Lv Livermorium
Ts Tennessine
Og Oganesson
""".strip().splitlines()
)

# Only unambiguous examples of conventional school-level groups.
ANIMALS = {
    "mammal": "bat whale dolphin tiger elephant dog cat human horse cow mouse lion rabbit kangaroo pangolin giraffe platypus",
    "bird": "eagle penguin ostrich parrot sparrow owl peacock flamingo duck chicken crow swan",
    "reptile": "snake turtle tortoise crocodile lizard gecko alligator chameleon iguana",
    "amphibian": "frog salamander toad newt",
    "fish": "shark salmon tuna seahorse goldfish trout eel ray",
    "insect": "bee butterfly ant beetle mosquito dragonfly grasshopper moth wasp",
    "arachnid": "spider scorpion tick mite",
}

EVENTS = {
    "the start of the French Revolution": (
        1789,
        "french revolution|start of the french revolution",
    ),
    "the start of World War I": (
        1914,
        "start of world war i|start of world war 1|start of wwi",
    ),
    "the end of World War I": (
        1918,
        "end of world war i|end of world war 1|end of wwi",
    ),
    "the start of World War II": (
        1939,
        "start of world war ii|start of world war 2|start of wwii",
    ),
    "the end of World War II": (
        1945,
        "end of world war ii|end of world war 2|end of wwii",
    ),
    "the founding of the United Nations": (
        1945,
        "founding of the un|founding of the united nations",
    ),
    "India's independence": (
        1947,
        "india's independence|indian independence|independence of india",
    ),
    "India becoming a republic": (
        1950,
        "india becoming a republic|india's first republic day",
    ),
    "the first crewed Moon landing": (
        1969,
        "moon landing|first moon landing|apollo 11 moon landing",
    ),
    "the fall of the Berlin Wall": (
        1989,
        "fall of the berlin wall|berlin wall falling",
    ),
    "German reunification": (1990, "german reunification|reunification of germany"),
}

# Country, capital and continent for unambiguous single-continent examples.
PLACES = """
India|New Delhi|Asia
Japan|Tokyo|Asia
China|Beijing|Asia
Nepal|Kathmandu|Asia
Bhutan|Thimphu|Asia
Pakistan|Islamabad|Asia
Bangladesh|Dhaka|Asia
Thailand|Bangkok|Asia
South Korea|Seoul|Asia
France|Paris|Europe
Germany|Berlin|Europe
United Kingdom|London|Europe
Italy|Rome|Europe
Portugal|Lisbon|Europe
Spain|Madrid|Europe
Greece|Athens|Europe
Sweden|Stockholm|Europe
Norway|Oslo|Europe
Poland|Warsaw|Europe
Canada|Ottawa|North America
Mexico|Mexico City|North America
Brazil|Brasilia|South America
Argentina|Buenos Aires|South America
Peru|Lima|South America
Colombia|Bogota|South America
Kenya|Nairobi|Africa
Ghana|Accra|Africa
Nigeria|Abuja|Africa
Ethiopia|Addis Ababa|Africa
Morocco|Rabat|Africa
""".strip()

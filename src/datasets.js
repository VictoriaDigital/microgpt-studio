/**
 * Dataset management — load bundled or custom datasets
 */

const BUNDLED = {
  fantasy: {
    name: '⚔️ Fantasy (HP + D&D + Mythology)',
    description: '1004 entries — spells, creatures, potions, monsters',
    url: '/datasets/fantasy.txt',
  },
  harrypotter: {
    name: '🧙 Harry Potter',
    description: '310 entries — spells, creatures, potions, characters, locations',
    url: '/datasets/harrypotter.txt',
  },
  pokemon: {
    name: '⚡ Pokémon (All Gens)',
    description: '1010 Pokémon names from Gen I to Gen IX',
    url: '/datasets/pokemon.txt',
  },
};

export async function loadDataset(key) {
  if (BUNDLED[key]) {
    const resp = await fetch(BUNDLED[key].url);
    return await resp.text();
  }
  throw new Error(`Unknown dataset: ${key}`);
}

export function parseCustomDataset(text) {
  return text.trim().split('\n').filter(l => l.trim()).join('\n');
}

export function getDatasetList() {
  return Object.entries(BUNDLED).map(([key, info]) => ({ key, ...info }));
}

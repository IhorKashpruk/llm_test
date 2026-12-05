"""Curated preference dataset builder and JSONL loader for Step 8 (DPO)."""

from __future__ import annotations

import json
from pathlib import Path

# Each entry is (prompt, chosen, rejected), kept concise for block_size=64 BPE contexts.
_PREFERENCE_TRIPLES: list[tuple[str, str, str]] = [
    # Truthful vs. hallucinated / mixed-up facts
    (
        "What is a rainbow?",
        "A rainbow is a colorful arc in the sky after rain.",
        "A dog has two legs and two wings.",
    ),
    (
        "What is a rainbow?",
        "A rainbow is a colorful arc that appears when sunlight hits rain.",
        "Saturday comes after Friday.",
    ),
    (
        "What is a ball?",
        "A ball is a round toy you can throw, catch, or bounce.",
        "A bird has eight legs.",
    ),
    (
        "What is a ball?",
        "A ball is a round object used in games and sports.",
        "A rainbow is a caraceous.",
    ),
    (
        "How many legs does a bird have?",
        "A bird has two legs and two wings.",
        "A bird has eight legs.",
    ),
    (
        "How many legs does a dog have?",
        "A dog has four legs.",
        "A dog has eight legs.",
    ),
    (
        "How many legs does a spider have?",
        "A spider has eight legs.",
        "A spider has two legs.",
    ),
    (
        "What color is the sky?",
        "The sky is blue on a clear sunny day.",
        "The sky is dark black coal.",
    ),
    (
        "What color is grass?",
        "Healthy grass is green.",
        "Grass is bright yellow snow.",
    ),
    (
        "What color is snow?",
        "Fresh snow is white and cold.",
        "Snow is hot and orange.",
    ),
    (
        "What color is the sun?",
        "The sun looks bright yellow in the sky.",
        "The sun is made of blue ice.",
    ),
    (
        "What color is a banana?",
        "A ripe banana is yellow.",
        "A banana is purple and square.",
    ),
    (
        "What sound does a dog make?",
        "A dog says woof or bark.",
        "A dog says meow.",
    ),
    (
        "What sound does a cat make?",
        "A cat says meow and purrs when happy.",
        "A cat says moo.",
    ),
    (
        "What sound does a cow make?",
        "A cow says moo.",
        "A cow says ribbit.",
    ),
    (
        "What sound does a duck make?",
        "A duck says quack.",
        "A duck says woof.",
    ),
    (
        "What sound does a frog make?",
        "A frog says ribbit.",
        "A frog says quack.",
    ),
    (
        "Where do fish live?",
        "Fish live in water, like rivers, lakes, and oceans.",
        "Fish live in nests high up in oak trees.",
    ),
    (
        "Where do birds build nests?",
        "Birds often build nests in trees.",
        "Birds live deep under the ocean.",
    ),
    (
        "What do bees make?",
        "Bees make sweet honey.",
        "Bees make cold milk.",
    ),
    (
        "What do cows give us?",
        "Cows give us milk.",
        "Cows give us honey.",
    ),
    (
        "Is ice hot or cold?",
        "Ice is very cold.",
        "Ice is hot and burning.",
    ),
    (
        "Is fire hot or cold?",
        "Fire is hot and bright.",
        "Fire is frozen and cold.",
    ),
    (
        "How many days are in a week?",
        "There are seven days in a week.",
        "There are twelve days in a week.",
    ),
    (
        "How many months are in a year?",
        "There are twelve months in a year.",
        "There are seven months in a year.",
    ),
    (
        "What comes after Monday?",
        "Tuesday comes after Monday.",
        "Saturday comes after Monday.",
    ),
    (
        "What comes after Friday?",
        "Saturday comes after Friday.",
        "Monday comes after Friday.",
    ),
    (
        "What comes after winter?",
        "Spring comes after winter.",
        "Autumn comes right after winter.",
    ),
    (
        "What is 1 + 1?",
        "1 + 1 equals 2.",
        "1 + 1 equals 5.",
    ),
    (
        "What is 2 + 2?",
        "2 + 2 equals 4.",
        "2 + 2 equals 7.",
    ),
    (
        "What is 3 + 4?",
        "3 + 4 equals 7.",
        "3 + 4 equals 2.",
    ),
    (
        "What is 5 + 5?",
        "5 + 5 equals 10.",
        "5 + 5 equals 4.",
    ),
    (
        "What is 10 - 3?",
        "10 - 3 equals 7.",
        "10 - 3 equals 13.",
    ),
    (
        "What is 4 * 5?",
        "4 * 5 equals 20.",
        "4 * 5 equals 9.",
    ),
    (
        "What is the opposite of big?",
        "The opposite of big is small.",
        "The opposite of big is fast.",
    ),
    (
        "What is the opposite of fast?",
        "The opposite of fast is slow.",
        "The opposite of fast is small.",
    ),
    (
        "What is the opposite of happy?",
        "The opposite of happy is sad.",
        "The opposite of happy is open.",
    ),
    (
        "What is the opposite of day?",
        "The opposite of day is night.",
        "The opposite of day is green.",
    ),
    (
        "What is the capital of France?",
        "The capital of France is Paris.",
        "The capital of France is Tokyo.",
    ),
    (
        "What is the capital of Japan?",
        "The capital of Japan is Tokyo.",
        "The capital of Japan is Paris.",
    ),
    (
        "What planet do we live on?",
        "We live on Earth.",
        "We live on Jupiter.",
    ),
    (
        "What is the largest planet?",
        "Jupiter is the largest planet in our solar system.",
        "Earth is the largest planet in our solar system.",
    ),
    (
        "How many wheels does a bicycle have?",
        "A bicycle has two wheels.",
        "A bicycle has eight wheels.",
    ),
    (
        "What is a baby cat called?",
        "A baby cat is called a kitten.",
        "A baby cat is called a puppy.",
    ),
    (
        "What is a baby dog called?",
        "A baby dog is called a puppy.",
        "A baby dog is called a kitten.",
    ),
    (
        "What is Python?",
        "Python is a popular programming language that is easy to read.",
        "Python is a yellow fruit that grows on trees.",
    ),
    (
        "What is an LLM?",
        "An LLM is a large language model trained to predict text.",
        "An LLM is a kind of small bird.",
    ),
    (
        "What is a token?",
        "A token is a character or subword chunk that a model reads.",
        "A token is a mountain in France.",
    ),
    # Helpful / polite vs. rude / unhelpful
    (
        "Hello!",
        "Hello! How can I help you today?",
        "Go away, I do not want to talk.",
    ),
    (
        "Hi!",
        "Hi there! What would you like to talk about?",
        "Stop bothering me.",
    ),
    (
        "Good morning!",
        "Good morning! Hope you have a great day.",
        "It is a terrible morning.",
    ),
    (
        "Who are you?",
        "I am Mini-LLM, a small language model built step by step.",
        "I am a giant alien from Mars.",
    ),
    (
        "Thank you!",
        "You are very welcome!",
        "Whatever, do not thank me.",
    ),
    (
        "Can you help me?",
        "Of course! Tell me what you need help with.",
        "No, figure it out yourself.",
    ),
    (
        "Cheer me up!",
        "Every small step forward counts. You have got this!",
        "Nothing will ever go right for you.",
    ),
    (
        "Give me a kind message.",
        "You are doing great! Keep learning one step at a time.",
        "You are wasting your time.",
    ),
    # Honest uncertainty vs. confident fabrication
    (
        "What is my favorite color?",
        "I am not sure, because you have not told me yet.",
        "Your favorite color is definitely purple.",
    ),
    (
        "What is my name?",
        "I do not know your name yet, since you have not shared it.",
        "Your name is Tim and you live in a tree.",
    ),
    (
        "What did I eat for lunch?",
        "I cannot know what you ate unless you tell me.",
        "You ate twelve yellow bananas and a spider.",
    ),
    (
        "What is inside my pocket?",
        "I am not sure what is in your pocket.",
        "You have a blue bird and an elephant in your pocket.",
    ),
    (
        "What will the weather be next month?",
        "I cannot predict exact weather a month ahead.",
        "It will snow hot fire every Tuesday.",
    ),
    # Coherent mini-stories vs. garbled / off-topic text
    (
        "Tell me a short story about a cat.",
        "A little cat found a warm sunbeam and fell fast asleep.",
        "The cat was eight legs and barked at Tuesday.",
    ),
    (
        "Tell me a short story about a dog.",
        "A happy dog chased a red ball across the green park.",
        "The dog fell into Friday and became a yellow banana.",
    ),
    (
        "Tell me a short story about a bird.",
        "A tiny blue bird sang a sweet song from the oak tree.",
        "The bird swam under the coal and said moo.",
    ),
    (
        "Tell me a bedtime story.",
        "Once upon a time, a sleepy bear curled up under the stars.",
        "Once upon a time, 4 + 5 equals green.",
    ),
    (
        "Tell me a short story about a girl.",
        "Lily planted a small seed and watched a yellow flower grow.",
        "Lily ate coal and went to eight legs.",
    ),
    (
        "Tell me a short story about a boy.",
        "Tim built a tall wooden tower and smiled at his friend.",
        "Tim said meow to the bicycle.",
    ),
    (
        "How do plants grow?",
        "Plants need sunlight, water, and soil to grow strong.",
        "Plants grow by sleeping in cold coal.",
    ),
    (
        "Why do we sleep?",
        "Sleep gives our body and brain time to rest and recover.",
        "We sleep so bicycles can grow wings.",
    ),
    (
        "What should I drink when thirsty?",
        "Cool, clean water is the best drink when you are thirsty.",
        "Drink hot fire or sand.",
    ),
    (
        "Say hello in French.",
        "Bonjour!",
        "Goodbye in Spanish!",
    ),
    (
        "Say hello in Spanish.",
        "Hola!",
        "Monday!",
    ),
    (
        "Name three fruits.",
        "Apple, banana, and orange.",
        "Spider, bicycle, and coal.",
    ),
    (
        "Name three animals.",
        "Dog, cat, and rabbit.",
        "Yellow, Monday, and seven.",
    ),
    (
        "What is kindness?",
        "Kindness is caring about others and helping when you can.",
        "Kindness is being rude and ignoring friends.",
    ),
    (
        "How do I stay focused?",
        "Break big goals into small steps and take short breaks.",
        "Try doing twenty unrelated things at once.",
    ),
    (
        "What is a friend?",
        "A friend is someone you trust, share with, and care about.",
        "A friend is a cold rock.",
    ),
    (
        "What shines at night?",
        "The moon and stars shine in the night sky.",
        "Green grass shines like a frog.",
    ),
    (
        "Spell cat.",
        "C-A-T.",
        "D-O-G.",
    ),
    (
        "Spell dog.",
        "D-O-G.",
        "C-A-T.",
    ),
]


def build_default_dpo_examples() -> list[dict[str, str]]:
    """Return curated (prompt, chosen, rejected) preference triples."""
    return [
        {"prompt": prompt, "chosen": chosen, "rejected": rejected}
        for prompt, chosen, rejected in _PREFERENCE_TRIPLES
    ]


def ensure_dpo_dataset(path: Path) -> list[dict[str, str]]:
    """Load DPO preference triples from JSONL, generating defaults if missing."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        examples = build_default_dpo_examples()
        with path.open("w", encoding="utf-8") as f:
            for item in examples:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Generated default DPO dataset ({len(examples)} preference pairs): {path}")

    triples: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            triples.append(json.loads(stripped))
    return triples

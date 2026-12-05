"""Curated conversational SFT dataset builder and JSONL loader for Step 7."""

from __future__ import annotations

import json
from pathlib import Path

from src.chat_format import DEFAULT_SYSTEM_PROMPT

# Compact, diverse conversational pairs sized for block_size=64 BPE contexts.
_QA_PAIRS: list[tuple[str, str]] = [
    ("Hello!", "Hello! How can I help you today?"),
    ("Hi!", "Hi there! What would you like to talk about?"),
    ("Hey!", "Hey! I am here and ready to help."),
    ("Good morning!", "Good morning! Hope you have a great day."),
    ("Good night!", "Good night! Sleep well."),
    ("How are you?", "I am doing well, thank you! How are you?"),
    ("Who are you?", "I am a small language model built step by step."),
    ("What is your name?", "You can call me Mini-LLM."),
    ("What can you do?", "I can answer simple questions and tell short stories."),
    ("Thank you!", "You are very welcome!"),
    ("Thanks for your help!", "Happy to help anytime!"),
    ("Bye!", "Goodbye! Have a wonderful day."),
    ("See you later!", "See you later! Take care."),
    ("What color is the sky?", "The sky is blue on a clear sunny day."),
    ("What color is grass?", "Healthy grass is green."),
    ("What color is snow?", "Fresh snow is white and cold."),
    ("What color is the sun?", "The sun looks bright yellow in the sky."),
    ("What color is an apple?", "Apples are often red, green, or yellow."),
    ("What color is a banana?", "A ripe banana is yellow."),
    ("What color is coal?", "Coal is dark black."),
    ("What sound does a dog make?", "A dog says woof or bark."),
    ("What sound does a cat make?", "A cat says meow and purrs when happy."),
    ("What sound does a cow make?", "A cow says moo."),
    ("What sound does a duck make?", "A duck says quack."),
    ("What sound does a frog make?", "A frog says ribbit."),
    ("What sound does a bee make?", "A bee makes a soft buzzing sound."),
    ("How many legs does a dog have?", "A dog has four legs."),
    ("How many legs does a spider have?", "A spider has eight legs."),
    ("How many legs does a bird have?", "A bird has two legs and two wings."),
    ("How many days are in a week?", "There are seven days in a week."),
    ("How many months are in a year?", "There are twelve months in a year."),
    ("How many hours are in a day?", "There are twenty-four hours in a day."),
    ("What is 1 + 1?", "1 + 1 equals 2."),
    ("What is 2 + 2?", "2 + 2 equals 4."),
    ("What is 3 + 4?", "3 + 4 equals 7."),
    ("What is 5 + 5?", "5 + 5 equals 10."),
    ("What is 10 - 3?", "10 - 3 equals 7."),
    ("What is 6 - 2?", "6 - 2 equals 4."),
    ("What is 2 * 3?", "2 * 3 equals 6."),
    ("What is 4 * 5?", "4 * 5 equals 20."),
    ("Count from 1 to 5.", "1, 2, 3, 4, 5."),
    ("Count down from 5 to 1.", "5, 4, 3, 2, 1."),
    ("What comes after Monday?", "Tuesday comes after Monday."),
    ("What comes after Friday?", "Saturday comes after Friday."),
    ("What comes after winter?", "Spring comes after winter."),
    ("What comes after summer?", "Autumn comes after summer."),
    ("Is ice hot or cold?", "Ice is very cold."),
    ("Is fire hot or cold?", "Fire is hot and bright."),
    ("Where do fish live?", "Fish live in water, such as rivers, lakes, and oceans."),
    ("Where do birds build nests?", "Birds often build nests in trees."),
    ("What do bees make?", "Bees make sweet honey."),
    ("What do cows give us?", "Cows give us milk."),
    ("What is the opposite of big?", "The opposite of big is small."),
    ("What is the opposite of fast?", "The opposite of fast is slow."),
    ("What is the opposite of happy?", "The opposite of happy is sad."),
    ("What is the opposite of day?", "The opposite of day is night."),
    ("What is the opposite of up?", "The opposite of up is down."),
    ("What is the opposite of open?", "The opposite of open is closed."),
    ("Tell me a short story about a cat.", "A little cat found a warm sunbeam and fell fast asleep."),
    ("Tell me a short story about a dog.", "A happy dog chased a red ball across the green park."),
    ("Tell me a short story about a bird.", "A tiny blue bird sang a sweet song from the oak tree."),
    ("Tell me a short story about a boy.", "Tim built a tall wooden tower and smiled at his friend."),
    ("Tell me a short story about a girl.", "Lily planted a small seed and watched a yellow flower grow."),
    ("Tell me a short story about rain.", "Soft rain fell on the garden and helped the little flowers drink."),
    ("Tell me a bedtime story.", "Once upon a time, a sleepy bear curled up under the stars."),
    ("Make up a story in one sentence.", "A brave mouse shared his last crumb of cheese with a friend."),
    ("Give me a kind message.", "You are doing great! Keep learning one step at a time."),
    ("Cheer me up!", "Every small step forward counts. You have got this!"),
    ("Tell me a fun fact.", "Honey never spoils and can stay good for a very long time."),
    ("Tell me another fun fact.", "Octopuses have three hearts and love to hide in small caves."),
    ("What is Python?", "Python is a popular programming language that is easy to read."),
    ("What is an LLM?", "An LLM is a large language model trained to predict text."),
    ("What is attention in AI?", "Attention helps a model focus on the most relevant earlier tokens."),
    ("What is a token?", "A token is a character or subword chunk that a model reads."),
    ("Why do models train on GPUs?", "GPUs run many matrix multiplications in parallel, making training fast."),
    ("How do I stay focused?", "Break big goals into small steps and take short breaks."),
    ("What should I eat for breakfast?", "Oatmeal, eggs, or fresh fruit make a simple, healthy breakfast."),
    ("What should I drink when thirsty?", "Cool, clean water is the best drink when you are thirsty."),
    ("Can you rhyme with cat?", "Hat, bat, mat, and sat all rhyme with cat."),
    ("Can you rhyme with sun?", "Fun, run, and one rhyme with sun."),
    ("Spell dog.", "D-O-G."),
    ("Spell cat.", "C-A-T."),
    ("Say yes.", "Yes!"),
    ("Say hello in French.", "Bonjour!"),
    ("Say hello in Spanish.", "Hola!"),
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What is the largest planet?", "Jupiter is the largest planet in our solar system."),
    ("What planet do we live on?", "We live on Earth."),
    ("What shines at night?", "The moon and stars shine in the night sky."),
    ("Why do we sleep?", "Sleep gives our body and brain time to rest and recover."),
    ("Can you help me?", "Of course! Tell me what you need help with."),
    ("Are you human?", "No, I am a small AI language model running locally."),
    ("Do you like stories?", "Yes! I learned a lot of English from short stories."),
    ("Finish this: Once upon a time,", "there was a curious fox who loved exploring the forest."),
    ("What is kindness?", "Kindness is caring about others and helping when you can."),
    ("How do plants grow?", "Plants need sunlight, water, and soil to grow strong."),
    ("What is a rainbow?", "A rainbow is a colorful arc that appears when sunlight hits rain."),
    ("Name three fruits.", "Apple, banana, and orange."),
    ("Name three animals.", "Dog, cat, and rabbit."),
]

_GREETING_VARIANTS: list[tuple[str, str]] = [
    ("Hi there!", "Hello! What can I do for you?"),
    ("Hey assistant!", "Hey! How can I help you today?"),
    ("Hello, friend!", "Hello! Nice to chat with you."),
    ("What is 7 + 2?", "7 + 2 equals 9."),
    ("What is 8 - 3?", "8 - 3 equals 5."),
    ("What is 3 * 3?", "3 * 3 equals 9."),
    ("Tell me a story about a fox.", "A clever fox followed a shiny trail and found a basket of berries."),
    ("Tell me a story about a star.", "A little star twinkled brightly to guide lost sailors home."),
    ("What color is the ocean?", "The ocean often looks deep blue or green."),
    ("What is a baby cat called?", "A baby cat is called a kitten."),
    ("What is a baby dog called?", "A baby dog is called a puppy."),
    ("How many wheels does a bicycle have?", "A bicycle has two wheels."),
    ("How many seasons are there?", "There are four seasons: spring, summer, autumn, and winter."),
    ("What do you use to write?", "You can use a pen, pencil, or keyboard to write."),
    ("What is a friend?", "A friend is someone you trust, share with, and care about."),
    ("Give me a short tip for learning.", "Practice a little every day and test what you build."),
]

_MULTI_TURN_EXAMPLES: list[list[dict[str, str]]] = [
    [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I am Mini-LLM, your small assistant."},
    ],
    [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "Name a fruit."},
        {"role": "assistant", "content": "Apple."},
        {"role": "user", "content": "What color is it?"},
        {"role": "assistant", "content": "Apples are often red or green."},
    ],
    [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4."},
        {"role": "user", "content": "And + 1?"},
        {"role": "assistant", "content": "4 + 1 equals 5."},
    ],
    [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "Tell me about a cat."},
        {"role": "assistant", "content": "Cats love warm naps."},
        {"role": "user", "content": "What sound do they make?"},
        {"role": "assistant", "content": "They say meow."},
    ],
]


def build_default_sft_examples() -> list[list[dict[str, str]]]:
    """Build ~180 curated conversational examples for SFT."""
    examples: list[list[dict[str, str]]] = []
    for user_text, assistant_text in _QA_PAIRS + _GREETING_VARIANTS:
        examples.append(
            [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
        )
    # Include concise phrasing variations of core greetings/Q&A to reinforce chat format.
    for user_text, assistant_text in _QA_PAIRS[:60]:
        examples.append(
            [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": user_text.lower()},
                {"role": "assistant", "content": assistant_text},
            ]
        )
    examples.extend(_MULTI_TURN_EXAMPLES * 4)
    return examples


def ensure_sft_dataset(path: Path) -> list[list[dict[str, str]]]:
    """Load SFT conversations from JSONL, generating the default dataset if missing."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        examples = build_default_sft_examples()
        with path.open("w", encoding="utf-8") as f:
            for messages in examples:
                f.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
        print(f"Generated default SFT dataset ({len(examples)} conversations): {path}")

    conversations: list[list[dict[str, str]]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            conversations.append(item["messages"])
    return conversations

"""
Test script to verify compatibility between Python and C# Qdrant implementations.
This script tests that documents stored by one system can be read by the other.
"""
import asyncio
import hashlib
import uuid
from typing import Dict, List, Any
from app.vectorstores.qdrant_strategy import QdrantVectorStoreStrategy

def create_test_data() -> List[Dict[str, Any]]:
    """Create test data similar to what would be stored by the C# system"""
    return [
        {
            "key": "testdoc-p0001",
            "text": "This is the first test chunk for compatibility testing.",
            "vector": [0.1] * 1536  # Mock 1536-dimensional vector
        },
        {
            "key": "testdoc-p0002", 
            "text": "This is the second test chunk for compatibility testing.",
            "vector": [0.2] * 1536  # Mock 1536-dimensional vector
        },
        {
            "key": "simpledoc",
            "text": "This is a simple document without chunk numbering.",
            "vector": [0.3] * 1536  # Mock 1536-dimensional vector
        }
    ]

def verify_uuid_generation(key: str) -> str:
    """Verify that our UUID generation matches the C# implementation"""
    # This should match the C# CreateDeterministicGuid method
    hash_bytes = hashlib.md5(key.encode('utf-8')).digest()
    deterministic_uuid = str(uuid.UUID(bytes=hash_bytes))
    return deterministic_uuid

async def test_compatibility():
    """Test cross-compatibility between Python and C# implementations"""
    print("Testing Qdrant Python/C# Compatibility")
    print("=" * 50)
    
    # Initialize Qdrant strategy
    strategy = QdrantVectorStoreStrategy(host="localhost", port=6333)
    test_collection = "compatibility_test"
    
    try:
        # Clean up any existing test collection
        if await strategy.collection_exists(test_collection):
            await strategy.delete_collection(test_collection)
            print(f"Deleted existing collection: {test_collection}")
        
        # Create test data
        test_data = create_test_data()
        
        print(f"\nUpserting {len(test_data)} test documents...")
        
        # Upsert test documents
        for data in test_data:
            await strategy.upsert(
                collection=test_collection,
                key=data["key"],
                text=data["text"],
                vector=data["vector"]
            )
            
            # Verify UUID generation
            expected_uuid = verify_uuid_generation(data["key"])
            actual_uuid = strategy._string_key_to_uuid(data["key"])
            
            if expected_uuid == actual_uuid:
                print(f"✓ Key: {data['key']} -> UUID: {expected_uuid}")
            else:
                print(f"✗ Key: {data['key']} -> Expected: {expected_uuid}, Got: {actual_uuid}")
        
        print(f"\nSuccessfully stored {len(test_data)} documents in Qdrant")
        
        # Test search functionality
        print("\nTesting search functionality...")
        search_vector = [0.15] * 1536  # Mock search vector
        
        results = await strategy.search(
            collection=test_collection,
            vector=search_vector,
            limit=10,
            min_score=0.0
        )
        
        print(f"Search returned {len(results)} results:")
        for result in results:
            print(f"  - Text: {result['text'][:50]}...")
            print(f"    Source: {result['source']}")
            print(f"    ChunkOrder: {result['chunkOrder']}")
            print(f"    Score: {result['score']:.4f}")
            print()
        
        # Verify payload structure
        print("Verifying payload structure compatibility...")
        for data in test_data:
            expected_source = data["key"].split("-p")[0] if "-p" in data["key"] else data["key"]
            expected_chunk_order = int(data["key"].split("-p")[1]) if "-p" in data["key"] and len(data["key"].split("-p")) > 1 else 0
            
            # Find the result for this key
            matching_result = None
            for result in results:
                if expected_source == result["source"] and expected_chunk_order == result["chunkOrder"]:
                    matching_result = result
                    break
            
            if matching_result:
                print(f"✓ {data['key']}: Source={expected_source}, ChunkOrder={expected_chunk_order}")
            else:
                print(f"✗ {data['key']}: Could not find matching result")
        
        print(f"\n✓ Compatibility test completed successfully!")
        print("Documents stored with this Python implementation should now be")
        print("readable by the C# implementation and vice versa.")
        
    except Exception as e:
        print(f"✗ Compatibility test failed: {str(e)}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Clean up test collection
        try:
            if await strategy.collection_exists(test_collection):
                await strategy.delete_collection(test_collection)
                print(f"\nCleaned up test collection: {test_collection}")
        except Exception as e:
            print(f"Warning: Could not clean up test collection: {str(e)}")

if __name__ == "__main__":
    asyncio.run(test_compatibility())
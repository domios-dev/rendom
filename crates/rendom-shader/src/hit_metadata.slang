// Object metadata for either hit of an inline ray query.
#define candidateObject(q) ((q).CandidateInstanceContributionToHitGroupIndex())
#define committedObject(q) ((q).CommittedInstanceContributionToHitGroupIndex())
#define candidateObjectInScene(q, kind) candidateObject(q)
#define committedObjectInScene(q, kind) committedObject(q)
